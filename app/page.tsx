import { ArrowUpRight, Mail } from "lucide-react";
import Link from "next/link";
import { BlogPostImage } from "@/components/blog-post-image";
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
        <div className="home-masthead-main">
          <Link aria-label={`About ${profile.name}`} className="home-avatar-link" href="/about">
            <img
              alt={profile.name}
              className="home-avatar"
              decoding="async"
              fetchPriority="high"
              height={76}
              src={profile.assets.avatar}
              width={76}
            />
          </Link>
          <div className="home-masthead-copy">
            <p className="home-kicker">{profile.headerTagline}</p>
            <h1>{profile.name}</h1>
            <p className="home-intro">{profile.intro}</p>
            <div className="home-quick-links">
              <Link className="quick-pill quick-pill-primary" href="/about">
                About &amp; Publications
              </Link>
              {profile.links.map((link) => (
                <a
                  className="quick-pill"
                  href={link.href}
                  key={link.label}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  {link.label}
                  <ArrowUpRight aria-hidden="true" size={13} strokeWidth={2} />
                </a>
              ))}
              <a className="quick-pill" href="/rss.xml">
                RSS
              </a>
            </div>
          </div>
        </div>
      </section>

      <section className="current-panel" aria-labelledby="current-work-heading">
        <div className="current-heading">
          <div>
            <p className="eyebrow">Current index</p>
            <h2 id="current-work-heading">Latest writing, notes &amp; readings</h2>
          </div>
          <Link className="section-action-link" href="/archive" prefetch={false}>
            All archive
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
              <h2>Research dispatches</h2>
            </div>
          </div>
          <p>Occasional updates on scientific AI systems, protein design, and technical writing.</p>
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
          <p className="mail-note">No noise · Confirm via inbox after subscribing.</p>
        </aside>
      </section>
    </div>
  );
}
