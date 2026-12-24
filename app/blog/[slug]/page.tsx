import "katex/dist/katex.min.css";
import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { BlogSectionNav } from "@/components/blog-section-nav";
import { BlogSourceMark } from "@/components/blog-source-mark";
import { BlogTags } from "@/components/blog-tags";
import { ReadingProgress } from "@/components/reading-progress";
import { blogPostContent } from "@/content/blog/content";
import { blogPosts, getBlogPost } from "@/content/blog/posts";
import { profile } from "@/content/profile";
import { formatDate } from "@/lib/content";

type BlogPostPageProps = {
  params: Promise<{
    slug: string;
  }>;
};

export const dynamicParams = false;

export function generateStaticParams() {
  return blogPosts
    .filter((post) => post.sourceType === "mdx")
    .map((post) => ({
      slug: post.slug
    }));
}

export async function generateMetadata({ params }: BlogPostPageProps): Promise<Metadata> {
  const { slug } = await params;
  const post = getBlogPost(slug);

  if (!post) {
    return {
      title: "Blog"
    };
  }

  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const canonicalUrl = `${siteUrl}${post.href}`;
  const ogImage = post.image
    ? post.image.startsWith("http")
      ? post.image
      : `${siteUrl}${post.image}`
    : undefined;

  return {
    title: post.title,
    description: post.summary,
    alternates: {
      canonical: post.href
    },
    ...(post.listed === false ? { robots: { index: false, follow: false } } : {}),
    openGraph: {
      type: "article",
      title: post.title,
      description: post.summary,
      url: canonicalUrl,
      publishedTime: post.date,
      ...(post.updated ? { modifiedTime: post.updated } : {}),
      ...(post.tags?.length ? { tags: post.tags } : {}),
      ...(ogImage ? { images: [{ url: ogImage, alt: post.title }] } : {})
    },
    twitter: {
      card: ogImage ? "summary_large_image" : "summary",
      title: post.title,
      description: post.summary,
      ...(ogImage ? { images: [ogImage] } : {})
    }
  };
}

export default async function BlogPostPage({ params }: BlogPostPageProps) {
  const { slug } = await params;
  const post = getBlogPost(slug);

  const Content = post ? blogPostContent[post.slug] : undefined;

  if (!post || post.sourceType !== "mdx" || !Content) {
    notFound();
  }

  const articleClassName = [
    "blog-article-page",
    `blog-article-${post.slug}`,
    post.language === "bilingual" ? "is-bilingual-article" : undefined
  ]
    .filter(Boolean)
    .join(" ");

  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const articleJsonLd = {
    "@context": "https://schema.org",
    "@type": "Article",
    headline: post.title,
    description: post.summary,
    datePublished: post.date,
    ...(post.updated ? { dateModified: post.updated } : {}),
    author: {
      "@type": "Person",
      name: profile.name,
      url: siteUrl
    },
    mainEntityOfPage: `${siteUrl}${post.href}`,
    ...(post.image
      ? {
          image: post.image.startsWith("http")
            ? post.image
            : `${siteUrl}${post.image}`
        }
      : {})
  };

  return (
    <>
      <ReadingProgress />
      <script
        dangerouslySetInnerHTML={{ __html: JSON.stringify(articleJsonLd) }}
        type="application/ld+json"
      />
      <article className={articleClassName}>
        <header className="blog-article-header">
          <Link className="back-link" href="/blog">
            Blog
          </Link>
          <div className="blog-article-title-line">
            <h1>{post.title}</h1>
            {post.badge ? <span className="blog-badge">{post.badge}</span> : null}
          </div>
          <p>{post.summary}</p>
          <div className="entry-meta">
            <span>{post.readingTime}</span>
            <span aria-hidden="true">·</span>
            <time dateTime={post.date}>{formatDate(post.date)}</time>
            {post.category ? (
              <>
                <span aria-hidden="true">·</span>
                <span>{post.category}</span>
              </>
            ) : null}
          </div>
          <BlogSourceMark source={post.source} variant="article" />
          <BlogTags tags={post.tags} />
        </header>
        <div
          className="mdx-body"
          data-pagefind-body={post.listed === false ? undefined : ""}
          data-pagefind-filter={post.listed === false ? undefined : "section:blog"}
        >
          <Content />
        </div>
        <BlogSectionNav />
      </article>
    </>
  );
}
