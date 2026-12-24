import { promises as fs } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { allowedBlogCategories } from "../content/blog/categories";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const postsRoot = path.join(repoRoot, "content/blog/posts");
const allowedCategories = new Set<string>(allowedBlogCategories);

function localDate() {
  const now = new Date();
  const localTime = now.getTime() - now.getTimezoneOffset() * 60_000;
  return new Date(localTime).toISOString().slice(0, 10);
}

function slugify(value: string) {
  return value
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

async function main() {
  const { values } = parseArgs({
    args: process.argv.slice(2),
    options: {
      category: { type: "string", default: "Build logs" },
      language: { type: "string", default: "en" },
      slug: { type: "string" },
      "source-status": { type: "string", default: "original" },
      title: { type: "string" }
    },
    strict: false
  });

  const title = typeof values.title === "string" ? values.title.trim() : "";
  const slug =
    typeof values.slug === "string" && values.slug.trim()
      ? values.slug.trim()
      : title
        ? slugify(title)
        : "";
  const category = typeof values.category === "string" ? values.category.trim() : "Build logs";
  const language = typeof values.language === "string" ? values.language.trim() : "en";
  const sourceStatus =
    typeof values["source-status"] === "string" ? values["source-status"].trim() : "original";

  if (!title || !slug) {
    throw new Error(
      'Usage: npm run blog:new -- --title "Post title" --slug "post-slug"'
    );
  }

  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) {
    throw new Error("Slug must use lowercase kebab-case.");
  }
  if (!allowedCategories.has(category)) {
    throw new Error(
      `Unknown category "${category}". Allowed: ${allowedBlogCategories.join(", ")}`
    );
  }
  if (!["imported", "original", "repost", "translation"].includes(sourceStatus)) {
    throw new Error("source-status must be original, translation, repost, or imported.");
  }
  if (!["bilingual", "en", "zh"].includes(language)) {
    throw new Error("language must be en, zh, or bilingual.");
  }

  const postDir = path.join(postsRoot, slug);
  const source =
    sourceStatus === "original"
      ? `  source: {\n    status: "original"\n  },`
      : `  source: {\n    status: ${JSON.stringify(sourceStatus)},\n    label: "转载 / 翻译",\n    originalTitle: "Replace with original title.",\n    originalUrl: "https://example.com/original"\n  },`;

  await fs.mkdir(postDir, { recursive: false });
  await fs.writeFile(
    path.join(postDir, "meta.ts"),
    `import type { BlogPostMeta } from "../../types";\n\nconst meta = {\n  title: ${JSON.stringify(title)},\n  summary: "Replace with a one-sentence summary.",\n  date: "${localDate()}",\n  sourceType: "mdx",\n  category: ${JSON.stringify(category)},\n  language: ${JSON.stringify(language)},\n${source}\n} satisfies BlogPostMeta;\n\nexport default meta;\n`,
    "utf8"
  );
  await fs.writeFile(
    path.join(postDir, "index.mdx"),
    `## Context\n\nStart the article here.\n\n## Notes\n\n- Add the main points.\n`,
    "utf8"
  );

  console.log(`Created content/blog/posts/${slug}/`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
