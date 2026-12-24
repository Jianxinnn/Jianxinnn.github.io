import "katex/dist/katex.min.css";
import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { BlogSectionNav } from "@/components/blog-section-nav";
import { BlogTags } from "@/components/blog-tags";
import { ReadingProgress } from "@/components/reading-progress";
import { getNote, notes } from "@/content/notes/notes";
import { profile } from "@/content/profile";
import { formatDate } from "@/lib/content";

type NotePageProps = {
  params: Promise<{
    slug: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  return notes.map((note) => ({
    slug: note.slug
  }));
}

export async function generateMetadata({ params }: NotePageProps): Promise<Metadata> {
  const { slug } = await params;
  const note = getNote(slug);

  if (!note) {
    return {
      title: "Notes"
    };
  }

  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const href = `/notes/${note.slug}/`;
  const ogImage = note.image
    ? note.image.startsWith("http")
      ? note.image
      : `${siteUrl}${note.image}`
    : undefined;

  return {
    title: note.title,
    description: note.summary,
    alternates: {
      canonical: href
    },
    openGraph: {
      type: "article",
      title: note.title,
      description: note.summary,
      url: `${siteUrl}${href}`,
      publishedTime: note.date,
      ...(note.updated ? { modifiedTime: note.updated } : {}),
      ...(ogImage ? { images: [{ url: ogImage, alt: note.title }] } : {})
    },
    twitter: {
      card: ogImage ? "summary_large_image" : "summary",
      title: note.title,
      description: note.summary,
      ...(ogImage ? { images: [ogImage] } : {})
    }
  };
}

export default async function NotePage({ params }: NotePageProps) {
  const { slug } = await params;
  const note = getNote(slug);
  const Content = note?.Content;

  if (!note || !Content) {
    notFound();
  }

  return (
    <>
      <ReadingProgress />
      <article className={`blog-article-page note-article-page note-article-${note.slug}`}>
        <header className="blog-article-header">
          <Link className="back-link" href="/notes">
            Notes
          </Link>
          <div className="blog-article-title-line">
            <h1>{note.title}</h1>
          </div>
          <p>{note.summary}</p>
          <div className="entry-meta">
            <span>{note.readingTime}</span>
            <span aria-hidden="true">·</span>
            <time dateTime={note.date}>{formatDate(note.date)}</time>
            <span aria-hidden="true">·</span>
            <span>Note</span>
          </div>
          <BlogTags linked={false} tags={note.tags} />
        </header>
        <div
          className="mdx-body"
          data-pagefind-body
          data-pagefind-filter="section:notes"
        >
          <Content />
        </div>
        <BlogSectionNav />
      </article>
    </>
  );
}
