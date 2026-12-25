"use client";

import { useLanguage } from "@/components/language-provider";
import type { BlogPostSource } from "@/content/blog/posts";
import { translateSourceStatus, uiCopy } from "@/lib/i18n";

type BlogSourceMarkProps = {
  className?: string;
  source?: BlogPostSource;
  variant?: "compact" | "article";
};

const statusLabels = {
  imported: "Imported",
  original: "Original",
  repost: "Repost",
  translation: "Translation"
} satisfies Record<string, string>;

export function BlogSourceMark({
  className = "",
  source,
  variant = "compact"
}: BlogSourceMarkProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].article;

  if (!source || source.status === "original") {
    return null;
  }

  const label =
    source.label ??
    translateSourceStatus(source.status, statusLabels[source.status], lang);
  const classes = ["blog-source-mark", `blog-source-mark-${variant}`, className]
    .filter(Boolean)
    .join(" ");

  if (!source.originalUrl) {
    return <span className={classes}>{label}</span>;
  }

  return (
    <span className={classes}>
      <span>{label}</span>
      {variant === "article" ? (
        <span aria-hidden="true" className="blog-source-sep"> · </span>
      ) : null}
      <a href={source.originalUrl} rel="noopener noreferrer" target="_blank">
        {variant === "article"
          ? `${t.originalPrefix} ${source.originalTitle ?? source.originalUrl}`
          : t.originalShort}
      </a>
    </span>
  );
}
