import { ArrowRight, ArrowUpRight, Mail, Rss } from "lucide-react";
import Link from "next/link";
import { BlogPostImage } from "@/components/blog-post-image";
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
        <div className="home-masthead-copy">
          <p className="home-kicker">{profile.headerTagline}</p>
          <h1>{profile.name}</h1>
          <p className="home-intro">{profile.intro}</p>
          <div className="home-quick-links">
            <Link className="quick-pill quick-pill-primary" href="/about">
              <span>About &amp; Publications</span>
              <ArrowRight aria-hidden="true" size={14} strokeWidth={2} />
            </Link>
            {githubLink ? (
              <a
                className="quick-pill"
                href={githubLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <GitHubIcon size={15} />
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
                <GoogleScholarIcon size={15} />
                <span>Google Scholar</span>
              </a>
            ) : null}
            <a className="quick-pill" href="/rss.xml">
              <Rss aria-hidden="true" size={14} strokeWidth={2.1} />
              <span>RSS</span>
            </a>
          </div>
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

        <div className="current-work-list">
          {currentWork.map((entry, index) => {
            const href = entry.href ?? `/archive#${entry.slug}`;

            return (
              <article
                className={`current-work-item ${entry.image ? "has-image" : "no-image"}`}
                key={entry.slug}
              >
                {entry.image ? (
                  <SmartLink
                    aria-label={entry.title}
                    className="current-work-image-link"
                    href={href}
                    isStaticHtml={entry.isStaticHtml}
                    prefetch={!entry.isStaticHtml}
                  >
                    <BlogPostImage
                      alt=""
                      className="current-work-image"
                      height={214}
                      priority={index === 0}
                      src={entry.image}
                      width={320}
                    />
                  </SmartLink>
                ) : null}
                <div className="current-work-copy">
                  <div className="entry-meta">
                    <time dateTime={entry.date}>{formatDate(entry.date)}</time>
                    <span aria-hidden="true">·</span>
                    <span className="entry-type-pill">{formatEntryType(entry.type)}</span>
                  </div>
                  <div className="current-title-line">
                    <h3>
                      <SmartLink
                        href={href}
                        isStaticHtml={entry.isStaticHtml}
                        prefetch={!entry.isStaticHtml}
                      >
                        {entry.title}
                      </SmartLink>
                    </h3>
                  </div>
                  <p>{entry.summary}</p>
                </div>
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
          <EntryList entries={history} />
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
