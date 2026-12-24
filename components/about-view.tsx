"use client";

import { ArrowUpRight, Mail, MapPin, Rss } from "lucide-react";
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
      <div className="about-dossier-layout">
        {/* Sticky Compact Left Identity Rail */}
        <aside
          className="about-sidebar"
          aria-label={lang === "zh" ? "个人信息与联系方式" : "Profile and contact links"}
        >
          <div className="about-sidebar-sticky">
            <div className="portrait-frame">
              <img
                alt={`${displayName} portrait`}
                className="profile-card-photo"
                decoding="async"
                fetchPriority="high"
                height={658}
                src={profile.assets.avatar}
                width={720}
              />
            </div>

            <div className="about-id-block">
              <h1>{displayName}</h1>
              <p className="about-secondary-name">{secondaryName}</p>
              <p className="about-path-line">{t.path}</p>
              <p className="about-credential">{t.credential}</p>
            </div>

            <div className="about-meta-list">
              <span className="about-meta-row">
                <MapPin aria-hidden="true" size={13} strokeWidth={1.85} />
                <span>{t.location}</span>
              </span>
              <a className="about-meta-row" href={`mailto:${profile.email}`}>
                <Mail aria-hidden="true" size={13} strokeWidth={1.85} />
                <span>{profile.email}</span>
              </a>
              {scholarLink ? (
                <a
                  className="about-meta-row"
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GoogleScholarIcon size={13} />
                  <span>Google Scholar</span>
                  <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.85} />
                </a>
              ) : null}
              {githubLink ? (
                <a
                  className="about-meta-row"
                  href={githubLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GitHubIcon size={13} />
                  <span>GitHub</span>
                  <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.85} />
                </a>
              ) : null}
              <a className="about-meta-row" href="/rss.xml">
                <Rss aria-hidden="true" size={13} strokeWidth={1.85} />
                <span>RSS</span>
              </a>
            </div>

            <nav
              aria-label={lang === "zh" ? "页面导航" : "On this page"}
              className="about-jump-nav"
            >
              <a href="#overview">{t.toc.overview}</a>
              <a href="#highlights">{t.toc.highlights}</a>
              <a href="#publications">{t.toc.publications}</a>
              <a href="#background">{t.toc.background}</a>
            </nav>
          </div>
        </aside>

        {/* Right High-Density Academic Stream */}
        <div className="about-stream">
          <section className="about-stream-section is-first" id="overview">
            <p className="about-lead">
              {t.bioIntroPrefix}
              <strong>{t.bioSchool1}</strong>
              {t.bioIntroMid}
              <strong>{t.bioHonor}</strong>
              {t.bioIntroMid2}
              <strong>{t.bioSchool2}</strong>
              {t.bioIntroSuffix}
            </p>
            <p className="about-sublead">{t.bioSecond}</p>
            <ul className="about-pillars-list">
              {t.researchPillars.map((pillar) => (
                <li key={pillar.title}>
                  <strong>{pillar.title}</strong>
                  <span aria-hidden="true">{lang === "zh" ? "：" : ": "}</span>
                  <span>{pillar.description}</span>
                </li>
              ))}
            </ul>
            <p className="about-contact-note">{t.contactPrompt}</p>
          </section>

          <section className="about-stream-section" id="highlights">
            <div className="about-stream-head">
              <h2>{t.highlightsTitle}</h2>
            </div>
            <ul className="about-highlights-list">
              {t.highlights.map((item, idx) => (
                <li key={`${item.year}-${idx}`}>
                  <span className="about-highlight-year">{item.year}</span>
                  <span className="about-highlight-text">{item.text}</span>
                </li>
              ))}
            </ul>
          </section>

          <section className="about-stream-section" id="publications">
            <div className="about-stream-head">
              <h2>{t.publicationsTitle}</h2>
              {scholarLink ? (
                <a
                  className="about-stream-head-link"
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <span>
                    {t.publicationsNote} Google Scholar
                  </span>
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
                              <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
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

          <section className="about-stream-section" id="background">
            <div className="about-stream-head">
              <h2>{t.backgroundTitle}</h2>
            </div>

            <div className="about-bg-group">
              <p className="about-bg-label">{t.educationLabel}</p>
              <div className="compact-cv-list">
                {t.education.map((item) => (
                  <article className="compact-cv-row" key={`${item.school}-${item.period}`}>
                    <div className="compact-cv-period">{item.period}</div>
                    <div className="compact-cv-main">
                      <div className="compact-cv-title-line">
                        <h3>{item.school}</h3>
                        <span className="compact-cv-role">{item.degree}</span>
                      </div>
                      {item.note ? <p className="compact-cv-desc">{item.note}</p> : null}
                    </div>
                  </article>
                ))}
              </div>
            </div>

            <div className="about-bg-group">
              <p className="about-bg-label">{t.industryLabel}</p>
              <div className="compact-cv-list">
                {t.industry.map((item) => (
                  <article className="compact-cv-row" key={`${item.company}-${item.period}`}>
                    <div className="compact-cv-period">
                      <span>{item.period}</span>
                      <span className="compact-cv-loc">{item.location}</span>
                    </div>
                    <div className="compact-cv-main">
                      <div className="compact-cv-title-line">
                        <h3>{item.company}</h3>
                        <span className="compact-cv-role">{item.role}</span>
                      </div>
                      <p className="compact-cv-desc">{item.description}</p>
                    </div>
                  </article>
                ))}
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
