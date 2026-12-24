"use client";

import { Lock } from "lucide-react";
import { BlogPostImage } from "@/components/blog-post-image";
import { useLanguage } from "@/components/language-provider";
import { SmartLink } from "@/components/smart-link";
import type { Entry } from "@/content/entries";
import {
  formatDateLocalized,
  formatEntryTypeLocalized,
  translateBadge
} from "@/lib/i18n";

type EntryListProps = {
  entries: Entry[];
  showImages?: boolean;
};

export function EntryList({ entries, showImages = true }: EntryListProps) {
  const { lang } = useLanguage();

  return (
    <div className="entry-list">
      {entries.map((entry, index) => {
        const href = entry.href ?? `/archive#${entry.slug}`;
        const hasImage = Boolean(showImages && entry.image);
        const prefetch = index < 3 && !entry.isStaticHtml;

        return (
          <article
            className={`entry-row ${hasImage ? "has-image" : "no-image"}`}
            key={entry.slug}
          >
            <div className="entry-copy">
              <div className="entry-title-line">
                <SmartLink
                  className="entry-title"
                  href={href}
                  isStaticHtml={entry.isStaticHtml}
                  prefetch={prefetch}
                >
                  {entry.title}
                </SmartLink>
                {entry.isProtected ? (
                  <span className="blog-badge" aria-label={translateBadge("Protected", lang)}>
                    <Lock aria-hidden="true" size={11} strokeWidth={2.2} />
                    {translateBadge("Protected", lang)}
                  </span>
                ) : null}
              </div>
              <p className="entry-summary">{entry.summary}</p>
              <div className="entry-meta">
                <time dateTime={entry.date}>
                  {formatDateLocalized(entry.date, lang)}
                </time>
                <span aria-hidden="true">·</span>
                <span>{formatEntryTypeLocalized(entry.type, lang)}</span>
              </div>
            </div>
            {hasImage && entry.image ? (
              <SmartLink
                aria-label={entry.title}
                className="entry-thumb-link"
                href={href}
                isStaticHtml={entry.isStaticHtml}
                prefetch={prefetch}
              >
                <BlogPostImage
                  alt=""
                  className="entry-thumb"
                  height={214}
                  src={entry.image}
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
