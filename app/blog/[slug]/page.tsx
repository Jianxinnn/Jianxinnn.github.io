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
import { blogPostContent } from "@/content/blog/content";
import { blogPosts, getBlogPost, sortBlogPosts } from "@/content/blog/posts";
import { profile } from "@/content/profile";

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

  const orderedPublic = sortBlogPosts().filter((item) => item.sourceType !== "encrypted");
  const currentIndex = orderedPublic.findIndex((item) => item.slug === post.slug);
  const newerPost = currentIndex > 0 ? orderedPublic[currentIndex - 1] : undefined;
  const olderPost =
    currentIndex >= 0 && currentIndex < orderedPublic.length - 1
      ? orderedPublic[currentIndex + 1]
      : undefined;

  const articleClassName = [
    "article-page",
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
      <ArticleEnhancer />
      <script
        dangerouslySetInnerHTML={{ __html: JSON.stringify(articleJsonLd) }}
        type="application/ld+json"
      />
      <article className={articleClassName}>
        <div className="article-layout">
          <div className="article-main">
            <ArticleHeader
              backHref="/blog"
              backLabel="Blog"
              badge={post.badge}
              category={post.category}
              date={post.date}
              readingTime={post.readingTime}
              source={post.source}
              summary={post.summary}
              tags={post.tags}
              title={post.title}
              updated={post.updated}
            />
            <div
              className="mdx-body"
              data-pagefind-body={post.listed === false ? undefined : ""}
              data-pagefind-filter={post.listed === false ? undefined : "section:blog"}
            >
              <Content />
            </div>
            <ArticleFooter
              backHref="/blog"
              backLabel="Blog"
              next={
                olderPost
                  ? {
                      date: olderPost.date,
                      href: olderPost.href,
                      isStaticHtml: olderPost.sourceType === "html",
                      title: olderPost.title
                    }
                  : undefined
              }
              prev={
                newerPost
                  ? {
                      date: newerPost.date,
                      href: newerPost.href,
                      isStaticHtml: newerPost.sourceType === "html",
                      title: newerPost.title
                    }
                  : undefined
              }
              sourceNote={post.source?.note}
            />
          </div>
          <BlogSectionNav />
        </div>
      </article>
    </>
  );
}
