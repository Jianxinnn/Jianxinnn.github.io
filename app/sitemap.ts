import type { MetadataRoute } from "next";
import {
  getBlogCategories,
  getBlogPage,
  getBlogSourceStats,
  getBlogTags,
  listedBlogPosts
} from "@/content/blog/posts";
import { notes } from "@/content/notes/notes";
import { profile } from "@/content/profile";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const entries: MetadataRoute.Sitemap = [
    { url: `${siteUrl}/`, changeFrequency: "weekly", priority: 1 },
    { url: `${siteUrl}/projects/`, changeFrequency: "monthly", priority: 0.85 },
    { url: `${siteUrl}/blog/`, changeFrequency: "weekly", priority: 0.9 },
    { url: `${siteUrl}/blog/archive/`, changeFrequency: "weekly", priority: 0.7 },
    { url: `${siteUrl}/notes/`, changeFrequency: "weekly", priority: 0.8 },
    { url: `${siteUrl}/readings/`, changeFrequency: "monthly", priority: 0.6 },
    { url: `${siteUrl}/about/`, changeFrequency: "monthly", priority: 0.7 },
    { url: `${siteUrl}/archive/`, changeFrequency: "weekly", priority: 0.7 }
  ];

  // Public blog posts (exclude encrypted & external URLs)
  for (const post of listedBlogPosts) {
    if (post.sourceType === "encrypted" || post.href.startsWith("http")) {
      continue;
    }

    entries.push({
      url: `${siteUrl}${post.href}`,
      lastModified: post.updated ?? post.date,
      changeFrequency: "monthly",
      priority: 0.85
    });
  }

  // Public notes
  for (const note of notes) {
    entries.push({
      url: `${siteUrl}/notes/${note.slug}/`,
      lastModified: note.updated ?? note.date,
      changeFrequency: "monthly",
      priority: 0.8
    });
  }

  // Paginated blog pages
  const { totalPages } = getBlogPage(1);
  for (let page = 2; page <= totalPages; page += 1) {
    entries.push({
      url: `${siteUrl}/blog/p/${page}/`,
      changeFrequency: "weekly",
      priority: 0.5
    });
  }

  // Categories, tags, and source filters
  for (const category of getBlogCategories()) {
    entries.push({
      url: `${siteUrl}/blog/categories/${category.slug}/`,
      changeFrequency: "weekly",
      priority: 0.6
    });
  }

  for (const tag of getBlogTags()) {
    entries.push({
      url: `${siteUrl}/blog/tags/${tag.slug}/`,
      changeFrequency: "weekly",
      priority: 0.5
    });
  }

  for (const source of getBlogSourceStats()) {
    entries.push({
      url: `${siteUrl}/blog/sources/${source.status}/`,
      changeFrequency: "weekly",
      priority: 0.5
    });
  }

  return entries;
}
