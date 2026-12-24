"use client";

import { ArrowUpRight, Rss } from "lucide-react";
import Link from "next/link";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { EntryList } from "@/components/entry-list";
import { useLanguage } from "@/components/language-provider";
import { SmartLink } from "@/components/smart-link";
import type { Entry } from "@/content/entries";
import { profile } from "@/content/profile";
import {
  formatDateLocalized,
  formatEntryTypeLocalized,
  uiCopy
} from "@/lib/i18n";

type HomeViewProps = {
  currentWork: Entry[];
  history: Entry[];
  newsletterAction: string;
};

export function HomeView({
  currentWork,
  history,
  newsletterAction
}: HomeViewProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].home;
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");

  return (
    <div className="page-shell">
      <section className="home-masthead">
        <div className="home-masthead-grid">
          <div className="home-masthead-copy">
            <p className="home-kicker">{t.kicker}</p>
            <h1>{profile.name}</h1>
            <p className="home-intro">{t.intro}</p>
            <nav
              aria-label={lang === "zh" ? "个人链接" : "Profile links"}
              className="home-quick-links"
            >
              <Link className="home-inline-link is-primary" href="/about">
                <span>{t.aboutLink}</span>
                <ArrowUpRight aria-hidden="true" size={14} strokeWidth={1.85} />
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
            <img
              alt={
                lang === "zh"
                  ? "手绘钢笔风训练家与肩上皮卡丘插画"
                  : "Hand-drawn pen-and-ink sketch of a trainer with Pikachu on his shoulder"
              }
              className="home-sketch-img"
              decoding="async"
              fetchPriority="high"
              height={553}
              src={profile.assets.homeSketch}
              width={560}
            />
          </Link>
        </div>
      </section>

      <section className="current-panel" aria-labelledby="current-work-heading">
        <div className="current-heading">
          <div>
            <p className="eyebrow">{t.selectedEyebrow}</p>
            <h2 id="current-work-heading">{t.selectedTitle}</h2>
          </div>
          <Link className="section-action-link" href="/archive" prefetch={false}>
            <span>{t.archive}</span>
            <ArrowUpRight aria-hidden="true" size={14} strokeWidth={1.85} />
          </Link>
        </div>

        <div className="editorial-strip">
          {currentWork.map((entry) => {
            const href = entry.href ?? `/archive#${entry.slug}`;

            return (
              <article className="editorial-item" key={entry.slug}>
                <div className="entry-meta">
                  <time dateTime={entry.date}>
                    {formatDateLocalized(entry.date, lang)}
                  </time>
                  <span aria-hidden="true">·</span>
                  <span>{formatEntryTypeLocalized(entry.type, lang)}</span>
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
          <div className="section-heading">
            <h2>{t.recentLog}</h2>
            <Link href="/archive" prefetch={false}>
              {t.archive}
            </Link>
          </div>
          <EntryList entries={history} showImages={false} />
        </div>

        <aside className="mail-panel" aria-label={t.newsletterTitle}>
          <p className="mail-kicker">{t.newsletterKicker}</p>
          <h2>{t.newsletterTitle}</h2>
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
        </aside>
      </section>
    </div>
  );
}
