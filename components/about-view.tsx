"use client";

import { ArrowUpRight, Mail } from "lucide-react";
import { Fragment } from "react";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { useLanguage } from "@/components/language-provider";
import { profile } from "@/content/profile";
import { translateLinkLabel, uiCopy } from "@/lib/i18n";

function renderAuthors(authors: string) {
  const parts = authors.split(/(J Tang)/g);

  return parts.map((part, index) =>
    part === "J Tang" ? (
      <strong className="author-self" key={index}>
        {part}
      </strong>
    ) : (
      <Fragment key={index}>{part}</Fragment>
    )
  );
}

export function AboutView() {
  const { lang } = useLanguage();
  const displayName = uiCopy[lang].name;
  const secondaryName = lang === "zh" ? profile.name : profile.nameZh;
  const t = uiCopy[lang].about;
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");

  return (
    <div className="about-page">
      {/* Row 1: Compact 3-Part Editorial Masthead */}
      <header className="cv-header">
        <div className="cv-portrait-wrap">
          <img
            alt={`${displayName} portrait`}
            className="cv-portrait"
            decoding="async"
            fetchPriority="high"
            height={658}
            src={profile.assets.avatar}
            width={720}
          />
        </div>

        <div className="cv-identity">
          <div className="cv-name-line">
            <h1>{displayName}</h1>
            <span className="cv-alt-name">{secondaryName}</span>
          </div>
          <p className="cv-bio">{t.bio}</p>
        </div>

        <aside
          className="cv-contact-col"
          aria-label={lang === "zh" ? "联系方式" : "Contact details"}
        >
          <span className="cv-contact-loc">{t.location}</span>
          <a className="cv-contact-email" href={`mailto:${profile.email}`}>
            <Mail aria-hidden="true" size={13} strokeWidth={1.85} />
            <span>{profile.email}</span>
          </a>
          <div className="cv-contact-links">
            {scholarLink ? (
              <a
                href={scholarLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <GoogleScholarIcon size={13} />
                <span>Scholar</span>
                <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.85} />
              </a>
            ) : null}
            {githubLink ? (
              <a
                href={githubLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <GitHubIcon size={13} />
                <span>GitHub</span>
                <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.85} />
              </a>
            ) : null}
          </div>
        </aside>
      </header>

      {/* Row 2: 4-Column Horizontal Research Pillars Band */}
      <section
        aria-label={lang === "zh" ? "研究方向" : "Research focus"}
        className="cv-pillars-band"
      >
        {t.pillars.map((pillar) => (
          <article className="cv-pillar" key={pillar.index}>
            <span aria-hidden="true" className="cv-pillar-num">
              {pillar.index}
            </span>
            <h2>{pillar.title}</h2>
            <p>{pillar.description}</p>
          </article>
        ))}
      </section>

      {/* Row 3: Compact Asymmetric 2-Column Body (Publications | Education & Industry) */}
      <div className="cv-main-grid">
        <section className="cv-col-pubs" aria-labelledby="cv-pubs-heading">
          <div className="cv-section-head">
            <h2 id="cv-pubs-heading">{t.publicationsTitle}</h2>
            {scholarLink ? (
              <a
                className="cv-head-link"
                href={scholarLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <span>{t.scholarLabel}</span>
                <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.85} />
              </a>
            ) : null}
          </div>
          <div className="publication-list">
            {profile.publications.map((publication) => (
              <article
                className="publication-item"
                key={`${publication.year}-${publication.title}`}
              >
                <div className="publication-year">{publication.year}</div>
                <div className="publication-main">
                  <h3>{publication.title}</h3>
                  <p className="publication-authors">
                    {renderAuthors(publication.authors)}
                  </p>
                  <div className="publication-bottom">
                    <p className="publication-venue">{publication.venue}</p>
                    {publication.links.length ? (
                      <div className="publication-links">
                        {publication.links.map((link) => (
                          <a
                            href={link.href}
                            key={link.label}
                            rel="noopener noreferrer"
                            target="_blank"
                          >
                            <span>{translateLinkLabel(link.label, lang)}</span>
                            <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.9} />
                          </a>
                        ))}
                      </div>
                    ) : null}
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>

        <aside className="cv-col-history" aria-label={lang === "zh" ? "背景经历" : "Background"}>
          <section className="cv-history-block" aria-labelledby="cv-edu-heading">
            <div className="cv-section-head">
              <h2 id="cv-edu-heading">{t.educationTitle}</h2>
            </div>
            <div className="cv-stack">
              {t.education.map((item) => (
                <article className="cv-entry" key={`${item.school}-${item.period}`}>
                  <div className="cv-entry-top">
                    <h3>{item.school}</h3>
                    <span className="cv-entry-period">{item.period}</span>
                  </div>
                  <p className="cv-entry-role">{item.degree}</p>
                  {item.note ? <p className="cv-entry-note">{item.note}</p> : null}
                </article>
              ))}
            </div>
          </section>

          <section className="cv-history-block" aria-labelledby="cv-ind-heading">
            <div className="cv-section-head">
              <h2 id="cv-ind-heading">{t.industryTitle}</h2>
            </div>
            <div className="cv-stack">
              {t.industry.map((item) => (
                <article className="cv-entry" key={`${item.company}-${item.period}`}>
                  <div className="cv-entry-top">
                    <h3>{item.company}</h3>
                    <span className="cv-entry-period">{item.period}</span>
                  </div>
                  <p className="cv-entry-role">
                    {item.role} · {item.location}
                  </p>
                  <p className="cv-entry-desc">{item.description}</p>
                </article>
              ))}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
