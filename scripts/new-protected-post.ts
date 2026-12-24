import { randomBytes } from "node:crypto";
import { promises as fs } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { allowedBlogCategories } from "../content/blog/categories";
import type { BlogLanguage } from "../content/blog/types";
import type { ProtectedPostRecord } from "../content/protected-posts";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const privateRoot = path.join(repoRoot, "private");
const privatePostsRoot = path.join(privateRoot, "protected-posts");
const passwordRegistryPath = path.join(privateRoot, "protected-post-passwords.md");
const metadataPath = path.join(repoRoot, "content/protected-posts.json");
const allowedCategories = new Set<string>(allowedBlogCategories);

function localDate() {
  const now = new Date();
  const localTime = now.getTime() - now.getTimezoneOffset() * 60_000;
  return new Date(localTime).toISOString().slice(0, 10);
}

function validateSlug(slug: string) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) {
    throw new Error("Slug must use lowercase letters, numbers, and hyphens.");
  }
}

function splitTags(value: string) {
  return value
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);
}

async function exists(filePath: string) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function ensurePasswordRegistry() {
  await fs.mkdir(privateRoot, { recursive: true });

  if (!(await exists(passwordRegistryPath))) {
    await fs.writeFile(
      passwordRegistryPath,
      [
        "# Protected post passwords",
        "",
        "This file is ignored by Git. Keep it local and back it up in a password manager.",
        "",
        "| slug | password | updated | plaintext |",
        "| --- | --- | --- | --- |",
        ""
      ].join("\n"),
      "utf8"
    );
  }
}

async function readMetadata() {
  try {
    return JSON.parse(await fs.readFile(metadataPath, "utf8")) as ProtectedPostRecord[];
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return [];
    }

    throw error;
  }
}

async function writeMetadata(records: ProtectedPostRecord[]) {
  await fs.writeFile(metadataPath, `${JSON.stringify(records, null, 2)}\n`, "utf8");
}

async function appendPassword(slug: string, plaintextPath: string) {
  await ensurePasswordRegistry();
  const registry = await fs.readFile(passwordRegistryPath, "utf8");

  if (registry.split("\n").some((line) => line.startsWith(`| ${slug} |`))) {
    return false;
  }

  const password = randomBytes(24).toString("base64url");
  const relativePlaintext = path.relative(repoRoot, plaintextPath);
  const row = `| ${slug} | ${password} | ${localDate()} | ${relativePlaintext} |`;

  await fs.writeFile(
    passwordRegistryPath,
    registry.endsWith("\n") ? `${registry}${row}\n` : `${registry}\n${row}\n`,
    "utf8"
  );

  return true;
}

async function createPlaintext(slug: string, title: string) {
  await fs.mkdir(privatePostsRoot, { recursive: true });
  const plaintextPath = path.join(privatePostsRoot, `${slug}.md`);

  if (await exists(plaintextPath)) {
    return { created: false, plaintextPath };
  }

  await fs.writeFile(
    plaintextPath,
    [
      `# ${title}`,
      "",
      "Write the protected article here.",
      "",
      "Keep sensitive assets inside this Markdown file or encrypt them separately.",
      ""
    ].join("\n"),
    "utf8"
  );

  return { created: true, plaintextPath };
}

async function main() {
  const { values } = parseArgs({
    args: process.argv.slice(2),
    options: {
      category: { type: "string" },
      date: { type: "string" },
      language: { type: "string" },
      section: { type: "string", default: "blog" },
      slug: { type: "string" },
      summary: { type: "string" },
      tags: { type: "string" },
      title: { type: "string" }
    },
    strict: false
  });

  const slug = typeof values.slug === "string" ? values.slug.trim() : "";
  const title = typeof values.title === "string" ? values.title.trim() : "";
  const summary = typeof values.summary === "string" ? values.summary.trim() : "";
  const date = (typeof values.date === "string" && values.date.trim()) || localDate();
  const category = typeof values.category === "string" ? values.category.trim() : "";
  const language = typeof values.language === "string" ? values.language.trim() : "";
  const section = typeof values.section === "string" ? values.section.trim() : "blog";
  const tags = splitTags(typeof values.tags === "string" ? values.tags : "");

  if (!slug || !title || !summary) {
    throw new Error(
      'Usage: npm run protected:new -- --slug my-post --title "My Post" --summary "Short public summary"'
    );
  }

  validateSlug(slug);

  if (section !== "blog" && section !== "notes") {
    throw new Error('section must be "blog" or "notes".');
  }
  if (category && !allowedCategories.has(category)) {
    throw new Error(
      `Unknown category "${category}". Allowed: ${allowedBlogCategories.join(", ")}`
    );
  }
  if (language && !["en", "zh", "bilingual"].includes(language)) {
    throw new Error("language must be en, zh, or bilingual.");
  }

  if (
    (await exists(path.join(repoRoot, "content/blog/posts", slug))) ||
    (await exists(path.join(repoRoot, "content/notes", slug)))
  ) {
    throw new Error(`Slug "${slug}" already exists in public blog posts or notes.`);
  }

  const { created, plaintextPath } = await createPlaintext(slug, title);
  const passwordAdded = await appendPassword(slug, plaintextPath);
  const records = await readMetadata();
  const existing = records.find((record) => record.slug === slug);

  if (!existing) {
    records.push({
      slug,
      title,
      summary,
      date,
      readingTime: "Protected",
      ...(section !== "blog" ? { section } : {}),
      ...(category ? { category } : {}),
      ...(language ? { language: language as BlogLanguage } : {}),
      ...(tags.length ? { tags } : {})
    });
    await writeMetadata(records);
  }

  console.log(`${created ? "Created" : "Found"} ${path.relative(repoRoot, plaintextPath)}`);
  console.log(`${passwordAdded ? "Added" : "Found"} password row in private/protected-post-passwords.md`);
  console.log(`${existing ? "Found" : "Added"} metadata in content/protected-posts.json`);
  console.log(`Run npm run protected:encrypt -- --slug ${slug} after editing the plaintext.`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
