import { execFile } from "node:child_process";
import { randomBytes, webcrypto } from "node:crypto";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs, promisify } from "node:util";
import { gunzipSync, gzipSync } from "node:zlib";
import type { ProtectedPostRecord } from "../content/protected-posts";

const execFileAsync = promisify(execFile);
const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const privatePostsRoot = path.join(repoRoot, "private/protected-posts");
const passwordRegistryPath = path.join(repoRoot, "private/protected-post-passwords.md");
const metadataPath = path.join(repoRoot, "content/protected-posts.json");
const encoder = new TextEncoder();
const decoder = new TextDecoder();

type EncryptedArticle = {
  version: 2;
  algorithm: "AES-GCM";
  kdf: "PBKDF2-SHA-256";
  iterations: number;
  compression: "gzip";
  salt: string;
  iv: string;
  ciphertext: string;
  encryptedAt: string;
};

function toBase64(value: ArrayBuffer | Uint8Array) {
  return Buffer.from(value instanceof Uint8Array ? value : new Uint8Array(value)).toString(
    "base64"
  );
}

function parseIterations(value?: string) {
  if (!value) {
    return 800_000;
  }

  const parsed = Number(value);

  if (!Number.isInteger(parsed) || parsed < 100_000) {
    throw new Error("Iterations must be an integer >= 100000.");
  }

  return parsed;
}

function parsePasswordRegistry(source: string) {
  const passwords = new Map<string, string>();

  for (const line of source.split("\n")) {
    const trimmed = line.trim();

    if (!trimmed.startsWith("|") || trimmed.includes("---")) {
      continue;
    }

    const cells = trimmed
      .split("|")
      .slice(1, -1)
      .map((cell) => cell.trim());

    if (cells[0] && cells[0] !== "slug" && cells[1]) {
      passwords.set(cells[0], cells[1]);
    }
  }

  return passwords;
}

async function readMetadata() {
  return JSON.parse(await fs.readFile(metadataPath, "utf8")) as ProtectedPostRecord[];
}

function outputPathForPost(post: ProtectedPostRecord) {
  const encryptedPath = post.encryptedPath ?? `/protected/${post.slug}.json`;
  const relativePath = encryptedPath.replace(/^\/+/, "");

  if (relativePath.split(/[\\/]/).includes("..")) {
    throw new Error(`${post.slug}: encryptedPath cannot contain '..'.`);
  }

  return path.join(repoRoot, "public", relativePath);
}

async function hasCwebp(): Promise<boolean> {
  try {
    await execFileAsync("cwebp", ["-version"]);
    return true;
  } catch {
    return false;
  }
}

async function optimizeEmbeddedImages(markdown: string): Promise<{
  markdown: string;
  convertedCount: number;
  savedBytes: number;
}> {
  const dataUriPattern = /data:image\/(png|jpe?g);base64,([A-Za-z0-9+/=]+)/gi;
  const matches = [...markdown.matchAll(dataUriPattern)];

  if (matches.length === 0 || !(await hasCwebp())) {
    return { markdown, convertedCount: 0, savedBytes: 0 };
  }

  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "protected-img-"));
  let convertedCount = 0;
  let savedBytes = 0;
  let output = "";
  let cursor = 0;

  try {
    for (let index = 0; index < matches.length; index += 1) {
      const match = matches[index];
      const matchStart = match.index ?? 0;
      const fullMatch = match[0];
      const ext = match[1].toLowerCase() === "png" ? "png" : "jpg";
      const base64Body = match[2];

      output += markdown.slice(cursor, matchStart);
      cursor = matchStart + fullMatch.length;

      const rawBuffer = Buffer.from(base64Body, "base64");
      if (rawBuffer.length < 16_384) {
        output += fullMatch;
        continue;
      }

      const inputFile = path.join(tempDir, `in-${index}.${ext}`);
      const outputFile = path.join(tempDir, `out-${index}.webp`);

      try {
        await fs.writeFile(inputFile, rawBuffer);
        await execFileAsync("cwebp", ["-q", "85", "-m", "4", "-quiet", inputFile, "-o", outputFile]);
        const webpBuffer = await fs.readFile(outputFile);

        if (webpBuffer.length < rawBuffer.length * 0.92) {
          const replacement = `data:image/webp;base64,${webpBuffer.toString("base64")}`;
          output += replacement;
          convertedCount += 1;
          savedBytes += fullMatch.length - replacement.length;
        } else {
          output += fullMatch;
        }
      } catch {
        output += fullMatch;
      }
    }

    output += markdown.slice(cursor);
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true });
  }

  return { markdown: output, convertedCount, savedBytes };
}

async function deriveAesKey(password: string, salt: Uint8Array, iterations: number) {
  const keyMaterial = await webcrypto.subtle.importKey(
    "raw",
    encoder.encode(password),
    "PBKDF2",
    false,
    ["deriveKey"]
  );

  return webcrypto.subtle.deriveKey(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt: Uint8Array.from(salt),
      iterations
    },
    keyMaterial,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"]
  );
}

async function verifyRoundtrip(
  encrypted: EncryptedArticle,
  password: string,
  expectedSlug: string
) {
  const salt = Buffer.from(encrypted.salt, "base64");
  const iv = Buffer.from(encrypted.iv, "base64");
  const ciphertext = Buffer.from(encrypted.ciphertext, "base64");
  const key = await deriveAesKey(password, salt, encrypted.iterations);
  const decryptedBuffer = await webcrypto.subtle.decrypt(
    {
      name: "AES-GCM",
      iv,
      additionalData: encoder.encode(`${expectedSlug}:v2`)
    },
    key,
    ciphertext
  );
  const inflated = gunzipSync(Buffer.from(decryptedBuffer));
  const payload = JSON.parse(decoder.decode(inflated)) as { slug?: string; markdown?: string };

  if (payload.slug !== expectedSlug || typeof payload.markdown !== "string") {
    throw new Error(`${expectedSlug}: roundtrip verification failed.`);
  }
}

async function encryptPost(
  post: ProtectedPostRecord,
  password: string,
  iterations: number,
  compressImages: boolean,
  verify: boolean
) {
  if (!password.trim()) {
    throw new Error(`${post.slug}: password cannot be empty.`);
  }
  if (password.length < 12) {
    console.warn(
      `WARN: ${post.slug} uses a short password (${password.length} chars); consider >= 12 chars for offline brute-force resistance.`
    );
  }

  const plaintextPath = path.join(privatePostsRoot, `${post.slug}.md`);
  const sourceMarkdown = await fs.readFile(plaintextPath, "utf8");
  const { markdown, convertedCount, savedBytes } = compressImages
    ? await optimizeEmbeddedImages(sourceMarkdown)
    : { markdown: sourceMarkdown, convertedCount: 0, savedBytes: 0 };

  const salt = randomBytes(16);
  const iv = randomBytes(12);
  const key = await deriveAesKey(password, salt, iterations);
  const payload = JSON.stringify({
    version: 2,
    slug: post.slug,
    title: post.title,
    summary: post.summary,
    date: post.date,
    markdown
  });
  const compressedPayload = gzipSync(Buffer.from(payload, "utf8"), { level: 9 });
  const ciphertext = await webcrypto.subtle.encrypt(
    {
      name: "AES-GCM",
      iv,
      additionalData: encoder.encode(`${post.slug}:v2`)
    },
    key,
    compressedPayload
  );
  const encrypted: EncryptedArticle = {
    version: 2,
    algorithm: "AES-GCM",
    kdf: "PBKDF2-SHA-256",
    iterations,
    compression: "gzip",
    salt: toBase64(salt),
    iv: toBase64(iv),
    ciphertext: toBase64(ciphertext),
    encryptedAt: new Date().toISOString()
  };

  if (verify) {
    await verifyRoundtrip(encrypted, password, post.slug);
  }

  const outputPath = outputPathForPost(post);
  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  const serialized = `${JSON.stringify(encrypted, null, 2)}\n`;
  await fs.writeFile(outputPath, serialized, "utf8");

  return {
    outputPath,
    outputBytes: Buffer.byteLength(serialized, "utf8"),
    convertedCount,
    savedBytes
  };
}

async function main() {
  const { values } = parseArgs({
    args: process.argv.slice(2),
    options: {
      all: { type: "boolean", default: false },
      iterations: { type: "string" },
      "no-image-compress": { type: "boolean", default: false },
      slug: { type: "string" },
      verify: { type: "boolean", default: true }
    },
    strict: false
  });

  const slug = typeof values.slug === "string" ? values.slug.trim() : "";
  const iterations = parseIterations(
    typeof values.iterations === "string" ? values.iterations.trim() : undefined
  );
  const encryptAll = values.all === true;
  const compressImages = values["no-image-compress"] !== true;
  const verify = values.verify !== false;

  if (!slug && !encryptAll) {
    throw new Error("Usage: npm run protected:encrypt -- --slug my-post (or --all)");
  }

  const records = await readMetadata();
  const passwordRegistry = parsePasswordRegistry(
    await fs.readFile(passwordRegistryPath, "utf8")
  );
  const posts = encryptAll ? records : records.filter((post) => post.slug === slug);

  if (posts.length === 0) {
    throw new Error(`No protected post metadata found for slug: ${slug}`);
  }

  for (const post of posts) {
    const password = passwordRegistry.get(post.slug);

    if (!password) {
      throw new Error(
        `${post.slug}: add a password row to private/protected-post-passwords.md`
      );
    }

    const result = await encryptPost(post, password, iterations, compressImages, verify);
    const sizeKb = Math.round(result.outputBytes / 1024);
    const imageInfo =
      result.convertedCount > 0
        ? ` (${result.convertedCount} embedded images -> WebP, saved ${Math.round(
            result.savedBytes / 1024
          )} KB)`
        : "";
    console.log(
      `Encrypted ${post.slug} -> ${path.relative(repoRoot, result.outputPath)} (${sizeKb} KB)${imageInfo}${
        verify ? " [verified]" : ""
      }`
    );
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
