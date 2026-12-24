import { promises as fs } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { blogPosts } from "../.generated/blog-posts";
import { allowedBlogCategories } from "../content/blog/categories";
import { allowedBlogTags } from "../content/blog/tags";
import { profile } from "../content/profile";
import protectedPostRecords from "../content/protected-posts.json";
import type { ProtectedPostRecord } from "../content/protected-posts";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const allowedCategories = new Set<string>(allowedBlogCategories);
const allowedTags = new Set<string>(allowedBlogTags);
const allowedLanguages = new Set(["bilingual", "en", "zh"]);
const allowedSourceStatuses = new Set(["imported", "original", "repost", "translation"]);
const allowedSourceTypes = new Set(["external", "html", "mdx"]);
const allowedProtectedSections = new Set(["blog", "notes"]);

async function exists(filePath: string) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

export function isStrictDate(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    return false;
  }

  const parsed = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
}

export function isValidUpdatedDate(value: string) {
  if (isStrictDate(value)) {
    return true;
  }

  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,3})?)?(?:Z|[+-]\d{2}:\d{2})$/.test(value)) {
    return !Number.isNaN(new Date(value).getTime());
  }

  return false;
}

async function checkPublicAsset(
  owner: string,
  assetPath: string,
  errors: string[],
  allowRemote = true
) {
  if (assetPath.startsWith("/")) {
    const normalized = assetPath.replace(/^\/+/, "");
    if (normalized.split(/[\\/]/).includes("..")) {
      errors.push(`${owner}: asset path cannot contain '..' (${assetPath})`);
      return;
    }

    const fullPath = path.join(repoRoot, "public", normalized);
    if (!(await exists(fullPath))) {
      errors.push(`${owner}: missing local asset ${assetPath}`);
    }
    return;
  }

  if (!allowRemote || !/^https:\/\//.test(assetPath)) {
    errors.push(`${owner}: asset must be a local /public path or HTTPS URL (${assetPath})`);
  }
}

async function checkMdxLocalImages(owner: string, mdxPath: string, errors: string[]) {
  const source = await fs.readFile(mdxPath, "utf8");
  const refs = new Set<string>();

  for (const match of source.matchAll(/src=["'](\/assets\/[^"']+)["']/g)) {
    refs.add(match[1]);
  }
  for (const match of source.matchAll(/!\[[^\]]*\]\((\/assets\/[^)]+)\)/g)) {
    refs.add(match[1]);
  }

  for (const ref of refs) {
    await checkPublicAsset(owner, ref, errors, false);
  }
}

async function main() {
  const errors: string[] = [];
  const allSlugs = new Map<string, string>();

  function registerSlug(slug: string, owner: string) {
    const existing = allSlugs.get(slug);
    if (existing) {
      errors.push(`${owner}: duplicate slug "${slug}" already used by ${existing}`);
    } else {
      allSlugs.set(slug, owner);
    }

    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) {
      errors.push(`${owner}: slug "${slug}" must use lowercase kebab-case`);
    }
  }

  // 1. Validate profile brand assets
  await checkPublicAsset("profile.assets.logo", profile.assets.logo, errors, false);
  await checkPublicAsset("profile.assets.avatar", profile.assets.avatar, errors, false);
  await checkPublicAsset(
    "profile.assets.homeSketchBase",
    profile.assets.homeSketchBase,
    errors,
    false
  );
  await checkPublicAsset(
    "profile.assets.homeSketchEar",
    profile.assets.homeSketchEar,
    errors,
    false
  );
  await checkPublicAsset(
    "profile.assets.homeSketchPaw",
    profile.assets.homeSketchPaw,
    errors,
    false
  );

  // 2. Validate public blog posts
  for (const post of blogPosts) {
    registerSlug(post.slug, `blog/${post.slug}`);

    if (!post.title.trim()) errors.push(`${post.slug}: title is required`);
    if (!post.summary.trim()) errors.push(`${post.slug}: summary is required`);
    if (!isStrictDate(post.date)) errors.push(`${post.slug}: date must be a real YYYY-MM-DD`);
    if (!post.readingTime.trim()) errors.push(`${post.slug}: readingTime is required`);
    if (!allowedSourceTypes.has(post.sourceType)) {
      errors.push(`${post.slug}: sourceType must be mdx, html, or external`);
    }
    if (post.updated && !isValidUpdatedDate(post.updated)) {
      errors.push(`${post.slug}: updated must be YYYY-MM-DD or ISO-8601 timestamp`);
    }
    if (post.category && !allowedCategories.has(post.category)) {
      errors.push(`${post.slug}: unknown category "${post.category}" in content/blog/categories.ts`);
    }
    if (post.language && !allowedLanguages.has(post.language)) {
      errors.push(`${post.slug}: language must be en, zh, or bilingual`);
    }
    if (post.source) {
      if (!allowedSourceStatuses.has(post.source.status)) {
        errors.push(`${post.slug}: source.status is not supported`);
      }
      if (
        post.source.status !== "original" &&
        post.source.originalUrl &&
        !/^https?:\/\//.test(post.source.originalUrl)
      ) {
        errors.push(`${post.slug}: source.originalUrl must start with http:// or https://`);
      }
      if (post.source.status !== "original" && !post.source.originalUrl) {
        errors.push(`${post.slug}: non-original posts should include source.originalUrl`);
      }
    }

    if (post.sourceType === "mdx") {
      const mdxPath = path.join(repoRoot, "content/blog/posts", post.slug, "index.mdx");
      if (!(await exists(mdxPath))) {
        errors.push(`${post.slug}: missing ${path.relative(repoRoot, mdxPath)}`);
      } else {
        await checkMdxLocalImages(`blog/${post.slug}`, mdxPath, errors);
      }
      if (post.href !== `/blog/${post.slug}/`) {
        errors.push(`${post.slug}: mdx href must be /blog/${post.slug}/`);
      }
    }

    if (post.sourceType === "html") {
      const htmlPath = path.join(repoRoot, "public/blog", post.slug, "index.html");
      if (!(await exists(htmlPath))) {
        errors.push(`${post.slug}: missing ${path.relative(repoRoot, htmlPath)}`);
      }
      if (post.href !== `/blog/${post.slug}/`) {
        errors.push(`${post.slug}: html href must be /blog/${post.slug}/`);
      }
    }

    if (post.sourceType === "external" && !/^https?:\/\//.test(post.href)) {
      errors.push(`${post.slug}: external href must start with http:// or https://`);
    }

    if (post.image) {
      await checkPublicAsset(`blog/${post.slug}`, post.image, errors);
    }

    const seenTags = new Set<string>();
    for (const tag of post.tags ?? []) {
      if (!allowedTags.has(tag)) {
        errors.push(`${post.slug}: unknown tag "${tag}" in content/blog/tags.ts`);
      }
      if (seenTags.has(tag)) {
        errors.push(`${post.slug}: duplicate tag "${tag}"`);
      }
      seenTags.add(tag);
    }
  }

  // 3. Validate protected posts & ciphertext files
  const protectedRecords = protectedPostRecords as ProtectedPostRecord[];
  for (const post of protectedRecords) {
    registerSlug(post.slug, `protected/${post.slug}`);

    if (!post.title.trim()) errors.push(`protected/${post.slug}: title is required`);
    if (!post.summary.trim()) errors.push(`protected/${post.slug}: summary is required`);
    if (!isStrictDate(post.date)) {
      errors.push(`protected/${post.slug}: date must be a real YYYY-MM-DD`);
    }
    if (post.updated && !isValidUpdatedDate(post.updated)) {
      errors.push(`protected/${post.slug}: updated must be YYYY-MM-DD or ISO-8601 timestamp`);
    }
    if (post.section && !allowedProtectedSections.has(post.section)) {
      errors.push(`protected/${post.slug}: section must be "blog" or "notes"`);
    }
    if (post.category && !allowedCategories.has(post.category)) {
      errors.push(
        `protected/${post.slug}: unknown category "${post.category}" in content/blog/categories.ts`
      );
    }
    if (post.language && !allowedLanguages.has(post.language)) {
      errors.push(`protected/${post.slug}: language must be en, zh, or bilingual`);
    }
    if (post.image) {
      await checkPublicAsset(`protected/${post.slug}`, post.image, errors);
    }

    // Validate tags for protected blog posts (notes have freeform tags rendered unlinked)
    const section = post.section ?? "blog";
    const seenTags = new Set<string>();
    for (const tag of post.tags ?? []) {
      if (section === "blog" && !allowedTags.has(tag)) {
        errors.push(`protected/${post.slug}: unknown blog tag "${tag}" in content/blog/tags.ts`);
      }
      if (seenTags.has(tag)) {
        errors.push(`protected/${post.slug}: duplicate tag "${tag}"`);
      }
      seenTags.add(tag);
    }

    const encryptedPath = (post.encryptedPath ?? `/protected/${post.slug}.json`).replace(/^\/+/, "");
    const encryptedFullPath = path.join(repoRoot, "public", encryptedPath);
    if (!(await exists(encryptedFullPath))) {
      errors.push(`protected/${post.slug}: missing ciphertext file public/${encryptedPath}`);
    } else {
      try {
        const parsed = JSON.parse(await fs.readFile(encryptedFullPath, "utf8")) as Record<
          string,
          unknown
        >;
        if (
          (parsed.version !== 1 && parsed.version !== 2) ||
          parsed.algorithm !== "AES-GCM" ||
          parsed.kdf !== "PBKDF2-SHA-256" ||
          typeof parsed.iterations !== "number" ||
          parsed.iterations < 100_000 ||
          typeof parsed.ciphertext !== "string"
        ) {
          errors.push(`protected/${post.slug}: invalid encrypted payload header in public/${encryptedPath}`);
        }
      } catch {
        errors.push(`protected/${post.slug}: unreadable JSON in public/${encryptedPath}`);
      }
    }
  }

  // 4. Validate notes directories & MDX image references
  const notesRoot = path.join(repoRoot, "content/notes");
  const noteDirEntries = await fs.readdir(notesRoot, { withFileTypes: true });
  let noteCount = 0;

  for (const entry of noteDirEntries) {
    if (!entry.isDirectory()) {
      continue;
    }

    const slug = entry.name;
    const mdxPath = path.join(notesRoot, slug, "index.mdx");
    if (!(await exists(mdxPath))) {
      errors.push(`notes/${slug}: directory exists without index.mdx (orphan folder?)`);
      continue;
    }

    registerSlug(slug, `notes/${slug}`);
    await checkMdxLocalImages(`notes/${slug}`, mdxPath, errors);
    noteCount += 1;
  }

  // Validate note thumbnail/image references declared in content/notes/notes.ts & content/entries.ts
  for (const relFile of ["content/notes/notes.ts", "content/entries.ts"]) {
    const fileSource = await fs.readFile(path.join(repoRoot, relFile), "utf8");
    for (const match of fileSource.matchAll(/["'](\/assets\/[^"']+)["']/g)) {
      await checkPublicAsset(relFile, match[1], errors, false);
    }
  }

  if (errors.length) {
    console.error(errors.map((error) => `- ${error}`).join("\n"));
    process.exit(1);
  }

  console.log(
    `Validated ${blogPosts.length} blog posts, ${protectedRecords.length} protected posts, and ${noteCount} notes.`
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
