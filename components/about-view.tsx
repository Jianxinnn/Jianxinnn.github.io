"use client";

import { ArrowUpRight, Mail, MapPin } from "lucide-react";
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
      <div className="about-layout">
        {/* Sticky Left Profile Rail */}
        <aside
          className="about-rail"
          aria-label={lang === "zh" ? "个人信息与联系方式" : "Profile and contacts"}
        >
          <div className="about-rail-sticky">
            <div className="about-portrait-card">
              <img
                alt={`${displayName} portrait`}
                className="about-portrait-img"
                decoding="async"
                fetchPriority="high"
                height={658}
                src={profile.assets.avatar}
                width={720}
              />
            </div>

            <div className="about-rail-head">
              <h1>{displayName}</h1>
              <p className="about-rail-subname">{secondaryName}</p>
              <p className="about-rail-affil">{t.affiliation}</p>
            </div>

            <div className="about-rail-links">
              <span className="about-rail-item">
                <MapPin aria-hidden="true" size={13} strokeWidth={1.85} />
                <span>{t.location}</span>
              </span>
              <a className="about-rail-item" href={`mailto:${profile.email}`}>
                <Mail aria-hidden="true" size={13} strokeWidth={1.85} />
                <span>{profile.email}</span>
              </a>
              {scholarLink ? (
                <a
                  className="about-rail-item"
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
                  className="about-rail-item"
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

            <nav
              aria-label={lang === "zh" ? "页面目录" : "Sections"}
              className="about-rail-nav"
            >
              <a href="#overview">{t.nav.overview}</a>
              <a href="#publications">{t.nav.publications}</a>
              <a href="#education">{t.nav.education}</a>
              <a href="#experience">{t.nav.experience}</a>
            </nav>
          </div>
        </aside>

        {/* Right Compact Content Column */}
        <div className="about-content">
          <section className="about-section is-intro" id="overview">
            <p className="about-bio-text">{t.bio}</p>
            <div
              aria-label={lang === "zh" ? "研究方向" : "Research focus"}
              className="about-focus-chips"
            >
              {t.topics.map((topic) => (
                <span className="about-focus-chip" key={topic}>
                  <span aria-hidden="true" className="about-focus-dot" />
                  {topic}
                </span>
              ))}
            </div>
          </section>

          <section className="about-section" id="publications">
            <div className="about-sec-head">
              <h2>{t.publicationsTitle}</h2>
              {scholarLink ? (
                <a
                  className="about-sec-more"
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
                    <div className="publication-title-row">
                      <h3>{publication.title}</h3>
                      {publication.firstAuthor ? (
                        <span className="pub-first-tag">
                          {t.firstAuthorLabel}
                        </span>
                      ) : null}
                    </div>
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

          <section className="about-section" id="education">
            <div className="about-sec-head">
              <h2>{t.educationTitle}</h2>
            </div>
            <div className="about-record-list">
              {t.education.map((item) => (
                <article className="about-record" key={`${item.school}-${item.period}`}>
                  <div className="about-record-period">{item.period}</div>
                  <div className="about-record-body">
                    <div className="about-record-top">
                      <h3>{item.school}</h3>
                      <span className="about-record-role">{item.degree}</span>
                    </div>
                    {item.note ? (
                      <p className="about-honor-callout">{item.note}</p>
                    ) : null}
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section className="about-section" id="experience">
            <div className="about-sec-head">
              <h2>{t.industryTitle}</h2>
            </div>
            <div className="about-record-list">
              {t.industry.map((item) => (
                <article className="about-record" key={`${item.company}-${item.period}`}>
                  <div className="about-record-period">
                    <span>{item.period}</span>
                    <span className="about-record-loc">{item.location}</span>
                  </div>
                  <div className="about-record-body">
                    <div className="about-record-top">
                      <h3>{item.company}</h3>
                      <span className="about-record-role">{item.role}</span>
                    </div>
                    <p className="about-record-desc">{item.description}</p>
                  </div>
                </article>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
