"use client";

import { ArrowUpRight, Lock, Rss } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { useLanguage } from "@/components/language-provider";
import { SmartLink } from "@/components/smart-link";
import type { Entry } from "@/content/entries";
import { profile } from "@/content/profile";
import {
  formatEntryTypeLocalized,
  translateBadge,
  uiCopy
} from "@/lib/i18n";

type HomeViewProps = {
  currentWork: Entry[];
  history: Entry[];
  newsletterAction: string;
};

function formatCompactDate(date: string) {
  return date.replace(/-/g, ".");
}

export function HomeView({
  currentWork,
  history,
  newsletterAction
}: HomeViewProps) {
  const { lang } = useLanguage();
  const [isGreeting, setIsGreeting] = useState(true);
  const displayName = uiCopy[lang].name;

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setIsGreeting(false);
    }, 1900);
    return () => window.clearTimeout(timer);
  }, []);
  const t = uiCopy[lang].home;
  const newsItems = uiCopy[lang].about.news;
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");

  return (
    <div className="page-shell">
      <section className="home-masthead">
        <div className="home-masthead-grid">
          <div className="home-masthead-copy">
            <h1>{displayName}</h1>
            <p className="home-intro">{t.intro}</p>
            <nav
              aria-label={lang === "zh" ? "个人链接" : "Profile links"}
              className="home-quick-links"
            >
              <Link className="home-inline-link is-primary" href="/about">
                <span>{t.aboutLink}</span>
                <ArrowUpRight aria-hidden="true" size={14} strokeWidth={1.9} />
              </Link>
              {githubLink ? (
                <a
                  className="home-inline-link"
                  href={githubLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GitHubIcon size={14} />
                  <span>GitHub</span>
                </a>
              ) : null}
              {scholarLink ? (
                <a
                  className="home-inline-link"
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GoogleScholarIcon size={14} />
                  <span>Google Scholar</span>
                </a>
              ) : null}
              <a className="home-inline-link" href="/rss.xml">
                <Rss aria-hidden="true" size={13} strokeWidth={1.9} />
                <span>RSS</span>
              </a>
            </nav>
          </div>

          <Link
            aria-label={lang === "zh" ? `关于 ${profile.name}` : `About ${profile.name}`}
            className="home-sketch-link"
            href="/about"
          >
            <span className={isGreeting ? "home-sketch-stage is-greeting" : "home-sketch-stage"}>
              <img
                alt={
                  lang === "zh"
                    ? "手绘钢笔风训练家与肩上皮卡丘插画"
                    : "Hand-drawn pen-and-ink sketch of a trainer with Pikachu on his shoulder"
                }
                className="home-sketch-layer is-base"
                decoding="async"
                fetchPriority="high"
                height={553}
                src={profile.assets.homeSketchBase}
                width={560}
              />
              <img
                alt=""
                aria-hidden="true"
                className="home-sketch-layer is-ear"
                decoding="async"
                fetchPriority="high"
                height={553}
                src={profile.assets.homeSketchEar}
                width={560}
              />
              <img
                alt=""
                aria-hidden="true"
                className="home-sketch-layer is-paw"
                decoding="async"
                fetchPriority="high"
                height={553}
                src={profile.assets.homeSketchPaw}
                width={560}
              />
              <svg
                aria-hidden="true"
                className="home-sketch-sparks"
                fill="none"
                viewBox="0 0 560 553"
              >
                <path
                  className="sketch-spark is-bolt"
                  d="M28 118 L18 134 L27 134 L16 150"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="3.5"
                />
                <path
                  className="sketch-spark is-wave-arc"
                  d="M16 266 Q8 282 14 298"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeWidth="3.2"
                />
                <path
                  className="sketch-spark is-wave-arc-outer"
                  d="M6 272 Q0 284 5 296"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeWidth="2.6"
                />
              </svg>
            </span>
          </Link>
        </div>
      </section>

      <section className="current-panel" aria-labelledby="current-work-heading">
        <div className="home-sec-head">
          <h2 id="current-work-heading">{t.selectedTitle}</h2>
          <Link className="home-sec-link" href="/blog">
            <span>{t.allPosts}</span>
            <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
          </Link>
        </div>

        <div className="editorial-strip">
          {currentWork.map((entry, index) => {
            const href = entry.href ?? `/archive#${entry.slug}`;

            return (
              <article className="editorial-item" key={entry.slug}>
                <div className="editorial-item-top">
                  <div className="editorial-item-meta">
                    <span className="editorial-item-index">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <time dateTime={entry.date}>
                      {formatCompactDate(entry.date)}
                    </time>
                  </div>
                  <span className="home-type-tag">
                    {formatEntryTypeLocalized(entry.type, lang)}
                  </span>
                </div>
                <h3 className="editorial-item-title">
                  <SmartLink
                    href={href}
                    isStaticHtml={entry.isStaticHtml}
                    prefetch={!entry.isStaticHtml}
                  >
                    {entry.title}
                  </SmartLink>
                </h3>
                <p className="editorial-item-summary">{entry.summary}</p>
              </article>
            );
          })}
        </div>
      </section>

      <section className="home-log-layout">
        <div className="recent-log">
          <div className="home-sec-head">
            <h2>{t.recentLog}</h2>
            <Link className="home-sec-link" href="/archive" prefetch={false}>
              <span>{t.archive}</span>
              <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
            </Link>
          </div>

          <div className="home-log-list">
            {history.map((entry, index) => {
              const href = entry.href ?? `/archive#${entry.slug}`;
              const prefetch = index < 3 && !entry.isStaticHtml;

              return (
                <article className="home-log-row" key={entry.slug}>
                  <time className="home-log-date" dateTime={entry.date}>
                    {formatCompactDate(entry.date)}
                  </time>
                  <div className="home-log-main">
                    <SmartLink
                      className="home-log-title"
                      href={href}
                      isStaticHtml={entry.isStaticHtml}
                      prefetch={prefetch}
                    >
                      {entry.title}
                    </SmartLink>
                    <div className="home-log-meta">
                      <span className="home-log-kind">
                        {formatEntryTypeLocalized(entry.type, lang)}
                      </span>
                      {entry.isProtected ? (
                        <span
                          aria-label={translateBadge("Protected", lang)}
                          className="blog-badge"
                        >
                          <Lock aria-hidden="true" size={10} strokeWidth={2.2} />
                          {translateBadge("Protected", lang)}
                        </span>
                      ) : null}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </div>

        <aside className="home-side-rail">
          {newsItems.length ? (
            <section className="home-news-block" aria-label={t.newsTitle}>
              <div className="home-sec-head is-compact">
                <h2>{t.newsTitle}</h2>
                <Link className="home-sec-link" href="/about">
                  <span>{t.moreAbout}</span>
                  <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
                </Link>
              </div>
              <ul className="home-news-list">
                {newsItems.map((item, index) => (
                  <li
                    className={`home-news-item${index === 0 ? " is-latest" : ""}`}
                    key={`${item.date}-${item.highlight}`}
                  >
                    <div className="home-news-date-line">
                      <span aria-hidden="true" className="home-news-dot" />
                      <time>{item.date}</time>
                    </div>
                    <p>
                      {item.lead}
                      <strong>{item.highlight}</strong>
                      {item.tail}
                    </p>
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          <section className="mail-panel" aria-label={t.newsletterTitle}>
            <div className="home-sec-head is-compact">
              <h2>{t.newsletterTitle}</h2>
            </div>
            <p>{t.newsletterDesc}</p>
            <form action={newsletterAction} className="mail-form" method="post">
              <input
                aria-label={t.emailAria}
                name="email"
                placeholder={t.emailPlaceholder}
                required
                type="email"
              />
              <input name="embed" type="hidden" value="1" />
              <button type="submit">{t.subscribe}</button>
            </form>
            <p className="mail-note">{t.newsletterNote}</p>
          </section>
        </aside>
      </section>
    </div>
  );
}
