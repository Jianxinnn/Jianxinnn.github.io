"use client";

import { Lock } from "lucide-react";
import Link from "next/link";
import { BlogList } from "@/components/blog-list";
import { BlogSourceMark } from "@/components/blog-source-mark";
import { BlogTags } from "@/components/blog-tags";
import { EntryList } from "@/components/entry-list";
import { useLanguage } from "@/components/language-provider";
import { ReadingIndex } from "@/components/reading-index";
import { SmartLink } from "@/components/smart-link";
import type { BlogPost } from "@/content/blog/posts";
import type { Entry } from "@/content/entries";
import type { Reading } from "@/content/profile";
import {
  formatDateLocalized,
  formatEntryTypeLocalized,
  formatMonthGroupLocalized,
  formatMonthNameLocalized,
  translateBadge,
  translateCategory,
  translateCategoryDescription,
  translateReadingTime,
  translateSourceMeta,
  uiCopy
} from "@/lib/i18n";

export function NotesView({ entries }: { entries: Entry[] }) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].notes;

  return (
    <div className="notes-page">
      <header className="simple-page-header">
        <p className="eyebrow">{t.eyebrow}</p>
        <h1>{t.title}</h1>
        <p>{t.desc}</p>
      </header>
      <EntryList entries={entries} showImages={false} />
    </div>
  );
}

export function ReadingsView({ readings }: { readings: Reading[] }) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].readings;

  return (
    <div className="readings-page">
      <header className="simple-page-header compact-page-header">
        <p className="eyebrow">{t.eyebrow}</p>
        <h1>{t.title}</h1>
      </header>
      <ReadingIndex readings={readings} />
    </div>
  );
}

export function ArchiveView({
  groups
}: {
  groups: Array<{ entries: Entry[]; label: string }>;
}) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].archive;

  return (
    <div className="archive-page">
      <header className="simple-page-header">
        <p className="eyebrow">{t.eyebrow}</p>
        <h1>{t.title}</h1>
        <p>{t.desc}</p>
      </header>
      {groups.map((group) => {
        const heading = group.entries[0]
          ? formatMonthGroupLocalized(group.entries[0].date, lang)
          : group.label;

        return (
          <section className="archive-group" key={group.label}>
            <h2>{heading}</h2>
            {group.entries.map((entry) => (
              <article className="archive-entry" id={entry.slug} key={entry.slug}>
                <div className="entry-title-line">
                  <h3>
                    {entry.href ? (
                      <SmartLink
                        href={entry.href}
                        isStaticHtml={entry.isStaticHtml}
                        prefetch={false}
                      >
                        {entry.title}
                      </SmartLink>
                    ) : (
                      entry.title
                    )}
                  </h3>
                  {entry.isProtected ? (
                    <span
                      className="blog-badge"
                      aria-label={translateBadge("Protected", lang)}
                    >
                      <Lock aria-hidden="true" size={11} strokeWidth={2.2} />
                      {translateBadge("Protected", lang)}
                    </span>
                  ) : null}
                </div>
                <p>{entry.summary}</p>
                <div className="entry-meta">
                  <time dateTime={entry.date}>
                    {formatDateLocalized(entry.date, lang)}
                  </time>
                  <span aria-hidden="true">·</span>
                  <span>{formatEntryTypeLocalized(entry.type, lang)}</span>
                </div>
              </article>
            ))}
          </section>
        );
      })}
    </div>
  );
}

type BlogArchiveYear = {
  months: Array<{
    key: string;
    label: string;
    posts: BlogPost[];
  }>;
  posts: BlogPost[];
  year: string;
};

export function BlogArchiveView({ archive }: { archive: BlogArchiveYear[] }) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;

  return (
    <div className="blog-page">
      <header className="blog-index-header">
        <p className="eyebrow">{t.archiveEyebrow}</p>
        <h1>{t.archiveHeading}</h1>
        <p>{t.archiveDesc}</p>
        <Link className="back-link" href="/blog">
          {t.backToBlog}
        </Link>
      </header>

      <div className="blog-archive-list">
        {archive.map((group) => (
          <section
            className="blog-archive-year"
            id={`year-${group.year}`}
            key={group.year}
          >
            <div className="blog-archive-year-label">
              <h2>{group.year}</h2>
              <span>{t.postsCount(group.posts.length)}</span>
            </div>
            <div className="blog-archive-months">
              {group.months.map((month) => (
                <section
                  className="blog-archive-month"
                  id={`month-${month.key}`}
                  key={month.key}
                >
                  <div className="blog-archive-month-label">
                    <h3>{formatMonthNameLocalized(month.key, month.label, lang)}</h3>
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
                            {translateBadge(post.badge ?? "Protected", lang)}
                          </span>
                        ) : null}
                      </div>
                      <BlogSourceMark source={post.source} />
                      <p>{post.summary}</p>
                      <div className="entry-meta">
                        <time dateTime={post.date}>
                          {formatDateLocalized(post.date, lang)}
                        </time>
                        <span aria-hidden="true">·</span>
                        <span>{translateReadingTime(post.readingTime, lang)}</span>
                        {post.category ? (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{translateCategory(post.category, lang)}</span>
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

export function BlogCategoryView({
  description,
  label,
  posts
}: {
  description: string;
  label: string;
  posts: BlogPost[];
}) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;

  return (
    <div className="blog-page">
      <header className="blog-index-header">
        <p className="eyebrow">{t.categoryEyebrow}</p>
        <h1>{translateCategory(label, lang)}</h1>
        <p>{translateCategoryDescription(label, description, lang)}</p>
        <Link className="back-link" href="/blog">
          {t.backToBlog}
        </Link>
      </header>
      <BlogList posts={posts} />
    </div>
  );
}

export function BlogTagView({
  count,
  label,
  posts
}: {
  count: number;
  label: string;
  posts: BlogPost[];
}) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;

  return (
    <div className="blog-page">
      <header className="blog-index-header">
        <p className="eyebrow">{t.tagEyebrow}</p>
        <h1>{label}</h1>
        <p>{t.tagDesc(count)}</p>
        <Link className="back-link" href="/blog">
          {t.backToBlog}
        </Link>
      </header>
      <BlogList posts={posts} />
    </div>
  );
}

export function BlogSourceView({
  description,
  posts,
  status,
  title
}: {
  description: string;
  posts: BlogPost[];
  status: string;
  title: string;
}) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].blog;
  const meta = translateSourceMeta(status, title, description, lang);

  return (
    <div className="blog-page">
      <header className="blog-index-header">
        <p className="eyebrow">{t.sourceEyebrow}</p>
        <h1>{meta.title}</h1>
        <p>
          {meta.description} {t.sourceCountSuffix(posts.length)}
        </p>
        <Link className="back-link" href="/blog">
          {t.backToBlog}
        </Link>
      </header>
      <BlogList posts={posts} />
    </div>
  );
}

export function NotFoundView() {
  const { lang } = useLanguage();
  const t = uiCopy[lang].notFound;
  const nav = uiCopy[lang].nav;

  return (
    <div className="not-found-page">
      <p className="eyebrow">404</p>
      <h1>{t.title}</h1>
      <p>{t.desc}</p>
      <div className="not-found-actions">
        <Link className="not-found-primary" href="/">
          {nav["/"]}
        </Link>
        <Link href="/blog">{nav["/blog"]}</Link>
        <Link href="/notes">{nav["/notes"]}</Link>
        <Link href="/archive">{uiCopy[lang].footer.archive}</Link>
      </div>
    </div>
  );
}
