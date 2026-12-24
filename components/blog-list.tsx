"use client";

import { Lock } from "lucide-react";
import { BlogPostImage } from "@/components/blog-post-image";
import { BlogSourceMark } from "@/components/blog-source-mark";
import { BlogTags } from "@/components/blog-tags";
import { useLanguage } from "@/components/language-provider";
import { SmartLink } from "@/components/smart-link";
import type { BlogPost } from "@/content/blog/posts";
import { getDateYear } from "@/lib/content";
import {
  formatDateLocalized,
  translateBadge,
  translateCategory,
  translateReadingTime
} from "@/lib/i18n";

type BlogListProps = {
  posts: BlogPost[];
  showImages?: boolean;
};

export function BlogList({ posts, showImages = true }: BlogListProps) {
  const { lang } = useLanguage();

  return (
    <div className="blog-feed">
      {posts.map((post, index) => {
        const hasImage = Boolean(showImages && post.image);
        const isStaticHtml = post.sourceType === "html";
        const isProtected = post.sourceType === "encrypted";
        const prefetch = index < 3 && !isStaticHtml;

        return (
          <article
            className={`blog-card ${hasImage ? "has-image" : "no-image"}`}
            key={post.slug}
          >
            <div className="blog-card-copy">
              <div className="blog-title-line">
                <SmartLink
                  className="blog-card-title"
                  href={post.href}
                  isStaticHtml={isStaticHtml}
                  prefetch={prefetch}
                >
                  {post.title}
                </SmartLink>
                {post.badge ? (
                  <span className="blog-badge">
                    {isProtected ? <Lock aria-hidden="true" size={11} strokeWidth={2.2} /> : null}
                    {translateBadge(post.badge, lang)}
                  </span>
                ) : null}
              </div>
              <BlogSourceMark source={post.source} />
              <p>{post.summary}</p>
              <div className="entry-meta">
                <span>{translateReadingTime(post.readingTime, lang)}</span>
                <span aria-hidden="true">·</span>
                <time dateTime={post.date}>
                  {formatDateLocalized(post.date, lang)}
                </time>
                {post.category ? (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{translateCategory(post.category, lang)}</span>
                  </>
                ) : null}
              </div>
              <BlogTags tags={post.tags} />
            </div>
            <SmartLink
              className="blog-card-year"
              href={post.href}
              isStaticHtml={isStaticHtml}
              prefetch={prefetch}
            >
              {getDateYear(post.date)}
            </SmartLink>
            {hasImage && post.image ? (
              <SmartLink
                aria-label={post.title}
                className="blog-card-image-link"
                href={post.href}
                isStaticHtml={isStaticHtml}
                prefetch={prefetch}
              >
                <BlogPostImage
                  alt=""
                  className="blog-card-image"
                  height={214}
                  priority={index < 4}
                  src={post.image}
                  width={320}
                />
              </SmartLink>
            ) : null}
          </article>
        );
      })}
    </div>
  );
}
