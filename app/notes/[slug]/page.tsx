import "katex/dist/katex.min.css";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import {
  ArticleEnhancer,
  ArticleFooter,
  ArticleHeader
} from "@/components/article-chrome";
import { BlogSectionNav } from "@/components/blog-section-nav";
import { ReadingProgress } from "@/components/reading-progress";
import { getNote, notes } from "@/content/notes/notes";
import { profile } from "@/content/profile";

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

  const orderedNotes = [...notes].sort(
    (a, b) =>
      new Date(`${b.date}T00:00:00Z`).getTime() - new Date(`${a.date}T00:00:00Z`).getTime()
  );
  const currentIndex = orderedNotes.findIndex((item) => item.slug === note.slug);
  const newerNote = currentIndex > 0 ? orderedNotes[currentIndex - 1] : undefined;
  const olderNote =
    currentIndex >= 0 && currentIndex < orderedNotes.length - 1
      ? orderedNotes[currentIndex + 1]
      : undefined;

  return (
    <>
      <ReadingProgress />
      <ArticleEnhancer />
      <article className={`article-page note-article-page note-article-${note.slug}`}>
        <div className="article-layout">
          <div className="article-main">
            <ArticleHeader
              backHref="/notes"
              backLabel="Notes"
              category="Research note"
              date={note.date}
              linkedTags={false}
              readingTime={note.readingTime}
              summary={note.summary}
              tags={note.tags}
              title={note.title}
              updated={note.updated}
            />
            <div
              className="mdx-body"
              data-pagefind-body
              data-pagefind-filter="section:notes"
            >
              <Content />
            </div>
            <ArticleFooter
              backHref="/notes"
              backLabel="Notes"
              next={
                olderNote
                  ? {
                      date: olderNote.date,
                      href: `/notes/${olderNote.slug}/`,
                      title: olderNote.title
                    }
                  : undefined
              }
              prev={
                newerNote
                  ? {
                      date: newerNote.date,
                      href: `/notes/${newerNote.slug}/`,
                      title: newerNote.title
                    }
                  : undefined
              }
            />
          </div>
          <BlogSectionNav />
        </div>
      </article>
    </>
  );
}
