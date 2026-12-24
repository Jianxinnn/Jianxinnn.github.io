import { ArrowRight, ArrowUpRight, Mail, Rss } from "lucide-react";
import Link from "next/link";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { EntryList } from "@/components/entry-list";
import { SmartLink } from "@/components/smart-link";
import { entries } from "@/content/entries";
import { profile } from "@/content/profile";
import { formatDate, formatEntryType, sortEntries } from "@/lib/content";

export default function HomePage() {
  const allEntries = sortEntries(entries);
  const currentWork = allEntries
    .filter((entry) => !entry.isProtected && !entry.href?.startsWith("/protected/"))
    .slice(0, 3);
  const currentWorkSlugs = new Set(currentWork.map((entry) => entry.slug));
  const history = allEntries.filter((entry) => !currentWorkSlugs.has(entry.slug));
  const newsletterAction = `https://buttondown.com/api/emails/embed-subscribe/${profile.newsletter.buttondownUsername}`;
  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");
  const personJsonLd = {
    "@context": "https://schema.org",
    "@type": "Person",
    name: profile.name,
    url: siteUrl,
    image: `${siteUrl}${profile.assets.avatar}`,
    description: profile.intro,
    sameAs: profile.links.map((link) => link.href)
  };

  return (
    <div className="page-shell">
      <script
        dangerouslySetInnerHTML={{ __html: JSON.stringify(personJsonLd) }}
        type="application/ld+json"
      />

      <section className="home-masthead">
        <div className="home-masthead-grid">
          <div className="home-masthead-copy">
            <p className="home-kicker">{profile.headerTagline}</p>
            <h1>{profile.name}</h1>
            <p className="home-intro">{profile.intro}</p>
            <div className="home-quick-links">
              <Link className="home-about-link" href="/about">
                <span>About &amp; Publications</span>
                <ArrowRight aria-hidden="true" size={14} strokeWidth={2} />
              </Link>
              <span aria-hidden="true" className="home-links-sep" />
              {githubLink ? (
                <a
                  className="quick-pill"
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
                  className="quick-pill"
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GoogleScholarIcon size={14} />
                  <span>Google Scholar</span>
                </a>
              ) : null}
              <a className="quick-pill" href="/rss.xml">
                <Rss aria-hidden="true" size={13} strokeWidth={2.1} />
                <span>RSS</span>
              </a>
            </div>
          </div>

          <Link
            aria-label={`About ${profile.name}`}
            className="home-medallion-link"
            href="/about"
          >
            <span className="home-medallion">
              <img
                alt={profile.name}
                className="home-medallion-img"
                decoding="async"
                fetchPriority="high"
                height={180}
                src={profile.assets.cutoutAvatar}
                width={196}
              />
            </span>
          </Link>
        </div>
      </section>

      <section className="current-panel" aria-labelledby="current-work-heading">
        <div className="current-heading">
          <div>
            <p className="eyebrow">Selected</p>
            <h2 id="current-work-heading">Latest writing &amp; notes</h2>
          </div>
          <Link className="section-action-link" href="/archive" prefetch={false}>
            View archive
            <ArrowUpRight aria-hidden="true" size={14} strokeWidth={2} />
          </Link>
        </div>

        <div className="journal-featured-grid">
          {currentWork.map((entry, index) => {
            const href = entry.href ?? `/archive#${entry.slug}`;

            return (
              <article className="journal-card" key={entry.slug}>
                <div className="journal-card-top">
                  <span className="journal-index" aria-hidden="true">
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  <div className="entry-meta">
                    <time dateTime={entry.date}>{formatDate(entry.date)}</time>
                    <span aria-hidden="true">·</span>
                    <span className="entry-type-pill">{formatEntryType(entry.type)}</span>
                  </div>
                </div>
                <h3 className="journal-card-title">
                  <SmartLink
                    href={href}
                    isStaticHtml={entry.isStaticHtml}
                    prefetch={!entry.isStaticHtml}
                  >
                    {entry.title}
                  </SmartLink>
                </h3>
                <p className="journal-card-summary">{entry.summary}</p>
                <SmartLink
                  className="journal-card-read"
                  href={href}
                  isStaticHtml={entry.isStaticHtml}
                  prefetch={!entry.isStaticHtml}
                >
                  <span>Read</span>
                  <ArrowRight aria-hidden="true" size={13} strokeWidth={2} />
                </SmartLink>
              </article>
            );
          })}
        </div>
      </section>

      <section className="home-log-layout">
        <div className="recent-log">
          <div className="section-heading">
            <h2>Recent log</h2>
            <Link href="/archive" prefetch={false}>Archive</Link>
          </div>
          <EntryList entries={history} showImages={false} />
        </div>

        <aside className="mail-panel" aria-label="Email updates">
          <div className="mail-panel-header">
            <div className="mail-panel-icon" aria-hidden="true">
              <Mail size={17} strokeWidth={2} />
            </div>
            <div>
              <p className="mail-kicker">Newsletter</p>
              <h2>Email updates</h2>
            </div>
          </div>
          <p>Occasional notes on AI for science, protein design, and new essays.</p>
          <form action={newsletterAction} className="mail-form" method="post">
            <input
              aria-label="Email address"
              name="email"
              placeholder="you@domain.com"
              required
              type="email"
            />
            <input name="embed" type="hidden" value="1" />
            <button type="submit">Subscribe</button>
          </form>
          <p className="mail-note">Low frequency · Confirm via inbox after subscribing.</p>
        </aside>
      </section>
    </div>
  );
}
