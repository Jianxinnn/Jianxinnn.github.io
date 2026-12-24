import { blogPosts } from "@/content/blog/posts";
import { notes } from "@/content/notes/notes";
import { profile } from "@/content/profile";
import { protectedNotes } from "@/content/protected-posts";

export type EntryType = "project" | "note" | "writing" | "reading" | "talk" | "publication";

export type Entry = {
  slug: string;
  title: string;
  summary: string;
  date: string;
  type: EntryType;
  collaborators?: string;
  image?: string;
  href?: string;
  isStaticHtml?: boolean;
  isProtected?: boolean;
  pinned?: boolean;
  updated?: string;
};

function slugify(value: string) {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

const blogEntries: Entry[] = blogPosts
  .filter((post) => post.listed !== false)
  .map((post) => ({
    slug: post.slug,
    title: post.title,
    summary: post.summary,
    date: post.date,
    type: "writing",
    collaborators: post.tags?.join(" / ") ?? post.readingTime,
    image: post.image,
    href: post.href,
    isStaticHtml: post.sourceType === "html",
    isProtected: post.sourceType === "encrypted",
    pinned: post.featured,
    updated: post.updated
  }));

const noteEntries: Entry[] = [
  ...notes.map((note) => ({
    slug: note.slug,
    title: note.title,
    summary: note.summary,
    date: note.date,
    type: "note" as const,
    collaborators: note.tags?.join(" / ") ?? note.readingTime,
    image: note.image,
    href: `/notes/${note.slug}/`,
    updated: note.updated
  })),
  ...protectedNotes
    .filter((note) => note.listed !== false)
    .map((note) => ({
      slug: note.slug,
      title: note.title,
      summary: note.summary,
      date: note.date,
      type: "note" as const,
      collaborators: note.tags?.join(" / ") ?? note.readingTime,
      image: note.image,
      href: note.href,
      isProtected: true,
      updated: note.updated
    }))
];

const readingEntries: Entry[] = profile.readings.map((reading) => ({
  slug: `reading-${slugify(reading.title)}`,
  title: reading.title,
  summary: reading.description,
  date: `${reading.year}-01-01`,
  type: "reading",
  collaborators: reading.tags.join(" / "),
  href: "/readings"
}));

export const entries: Entry[] = [
  ...blogEntries,
  ...noteEntries,
  ...readingEntries
];
