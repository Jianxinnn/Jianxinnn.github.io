import type { Metadata } from "next";
import Link from "next/link";
import { Lock } from "lucide-react";
import { BlogSourceMark } from "@/components/blog-source-mark";
import { BlogTags } from "@/components/blog-tags";
import { SmartLink } from "@/components/smart-link";
import { getBlogArchiveByMonth } from "@/content/blog/posts";
import { formatDate } from "@/lib/content";

export const metadata: Metadata = {
  title: "Blog Archive",
  description: "All long-form posts organized by year and month.",
  alternates: {
    canonical: "/blog/archive/"
  }
};

export default function BlogArchivePage() {
  const archive = getBlogArchiveByMonth();

  return (
    <div className="blog-page">
      <header className="blog-index-header">
        <p className="eyebrow">Blog archive</p>
        <h1>All long-form posts by year and month.</h1>
        <p>Static archive for scanning older essays, translations, and build logs as the site grows.</p>
        <Link className="back-link" href="/blog">
          Blog
        </Link>
      </header>

      <div className="blog-archive-list">
        {archive.map((group) => (
          <section className="blog-archive-year" id={`year-${group.year}`} key={group.year}>
            <div className="blog-archive-year-label">
              <h2>{group.year}</h2>
              <span>{group.posts.length} posts</span>
            </div>
            <div className="blog-archive-months">
              {group.months.map((month) => (
                <section
                  className="blog-archive-month"
                  id={`month-${month.key}`}
                  key={month.key}
                >
                  <div className="blog-archive-month-label">
                    <h3>{month.label}</h3>
                    <span>{month.posts.length}</span>
                  </div>
                  {month.posts.map((post) => (
                    <article className="blog-archive-post" key={post.slug}>
                      <div className="blog-title-line">
                        <h4>
                          <SmartLink
                            href={post.href}
                            isStaticHtml={post.sourceType === "html"}
                            prefetch={false}
                          >
                            {post.title}
                          </SmartLink>
                        </h4>
                        {post.sourceType === "encrypted" ? (
                          <span className="blog-badge">
                            <Lock aria-hidden="true" size={11} strokeWidth={2.2} />
                            {post.badge ?? "Protected"}
                          </span>
                        ) : null}
                      </div>
                      <BlogSourceMark source={post.source} />
                      <p>{post.summary}</p>
                      <div className="entry-meta">
                        <time dateTime={post.date}>{formatDate(post.date)}</time>
                        <span aria-hidden="true">·</span>
                        <span>{post.readingTime}</span>
                        {post.category ? (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{post.category}</span>
                          </>
                        ) : null}
                      </div>
                      <BlogTags tags={post.tags} />
                    </article>
                  ))}
                </section>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
