import { ArrowUpRight, Rss } from "lucide-react";
import Link from "next/link";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { EntryList } from "@/components/entry-list";
import { PenPortrait } from "@/components/pen-portrait";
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
            <nav aria-label="Profile links" className="home-quick-links">
              <Link className="home-inline-link is-primary" href="/about">
                <span>About &amp; Publications</span>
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
            aria-label={`About ${profile.name}`}
            className="home-sketch-link"
            href="/about"
          >
            <PenPortrait className="home-sketch-svg" />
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
            <span>Archive</span>
            <ArrowUpRight aria-hidden="true" size={14} strokeWidth={1.85} />
          </Link>
        </div>

        <div className="editorial-strip">
          {currentWork.map((entry) => {
            const href = entry.href ?? `/archive#${entry.slug}`;

            return (
              <article className="editorial-item" key={entry.slug}>
                <div className="entry-meta">
                  <time dateTime={entry.date}>{formatDate(entry.date)}</time>
                  <span aria-hidden="true">·</span>
                  <span>{formatEntryType(entry.type)}</span>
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
            <h2>Recent log</h2>
            <Link href="/archive" prefetch={false}>Archive</Link>
          </div>
          <EntryList entries={history} showImages={false} />
        </div>

        <aside className="mail-panel" aria-label="Email updates">
          <p className="mail-kicker">Newsletter</p>
          <h2>Email updates</h2>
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
