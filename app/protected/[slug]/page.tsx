import "katex/dist/katex.min.css";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import {
  ArticleEnhancer,
  ArticleFooter,
  ArticleHeader
} from "@/components/article-chrome";
import { BlogSectionNav } from "@/components/blog-section-nav";
import { ProtectedArticle } from "@/components/protected-article";
import { ReadingProgress } from "@/components/reading-progress";
import { getProtectedPost, protectedPosts } from "@/content/protected-posts";

const placeholderSlug = "_placeholder";

type ProtectedPostPageProps = {
  params: Promise<{
    slug: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  const params = protectedPosts.map((post) => ({
    slug: post.slug
  }));

  return params.length ? params : [{ slug: placeholderSlug }];
}

export async function generateMetadata({
  params
}: ProtectedPostPageProps): Promise<Metadata> {
  const { slug } = await params;
  const post = getProtectedPost(slug);

  if (!post) {
    return {
      title: "Protected article",
      robots: {
        follow: false,
        index: false
      }
    };
  }

  return {
    title: post.title,
    description: post.summary,
    robots: {
      follow: false,
      index: false
    }
  };
}

export default async function ProtectedPostPage({ params }: ProtectedPostPageProps) {
  const { slug } = await params;
  const post = getProtectedPost(slug);

  if (slug === placeholderSlug && !post) {
    return (
      <article className="article-page protected-article-page">
        <div className="article-layout">
          <div className="article-main">
            <ArticleHeader
              backHref="/blog"
              backLabel="Blog"
              badge="Protected"
              date="2026-01-01"
              isProtected
              readingTime="Protected"
              summary="No protected article is configured yet."
              title="Protected article"
            />
          </div>
        </div>
      </article>
    );
  }

  if (!post) {
    notFound();
  }

  const isNoteSection = post.section === "notes";
  const backHref = isNoteSection ? "/notes" : "/blog";
  const backLabel = isNoteSection ? "Notes" : "Blog";

  return (
    <>
      <ReadingProgress />
      <ArticleEnhancer />
      <article className={`article-page protected-article-page protected-article-${post.slug}`}>
        <div className="article-layout">
          <div className="article-main">
            <ArticleHeader
              backHref={backHref}
              backLabel={backLabel}
              badge={post.badge ?? "Protected"}
              category={post.category ?? (isNoteSection ? "Research note" : undefined)}
              date={post.date}
              isProtected
              linkedTags={!isNoteSection && post.listed !== false}
              readingTime={post.readingTime}
              source={post.source}
              summary={post.summary}
              tags={post.tags}
              title={post.title}
              updated={post.updated}
            />
            <ProtectedArticle post={post} />
            <ArticleFooter
              backHref={backHref}
              backLabel={backLabel}
              sourceNote={post.source?.note}
            />
          </div>
          <BlogSectionNav />
        </div>
      </article>
    </>
  );
}
