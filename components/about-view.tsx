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
  const t = uiCopy[lang].about;
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");

  return (
    <div className="about-page">
      <section className="about-hero">
        <div className="about-intro">
          <h1>{displayName}</h1>
          <p className="about-role">{t.role}</p>
          <div className="about-prose">
            {t.bio.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
          </div>
          <div className="about-hero-footer">
            <span className="portrait-location">{t.location}</span>
            <span aria-hidden="true" className="about-meta-sep">·</span>
            <nav
              aria-label={lang === "zh" ? "联系方式" : "Contact links"}
              className="about-contact-row"
            >
              {githubLink ? (
                <a
                  href={githubLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GitHubIcon size={14} />
                  <span>GitHub</span>
                  <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.85} />
                </a>
              ) : null}
              {scholarLink ? (
                <a
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <GoogleScholarIcon size={14} />
                  <span>Google Scholar</span>
                  <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.85} />
                </a>
              ) : null}
              <a href={`mailto:${profile.email}`}>
                <Mail aria-hidden="true" size={14} strokeWidth={1.85} />
                <span>{profile.email}</span>
              </a>
            </nav>
          </div>
        </div>

        <aside
          className="about-portrait-column"
          aria-label={lang === "zh" ? "个人照片" : "Profile portrait"}
        >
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
        </aside>
      </section>

      <section className="about-block">
        <div className="about-section-label">
          <p className="eyebrow">{t.researchEyebrow}</p>
          <h2>{t.researchTitle}</h2>
        </div>
        <div className="research-focus-grid">
          {t.researchPillars.map((pillar) => (
            <article className="research-focus-item" key={pillar.title}>
              <h3>{pillar.title}</h3>
              <p>{pillar.description}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="about-block">
        <div className="about-section-label">
          <p className="eyebrow">{t.educationEyebrow}</p>
          <h2>{t.educationTitle}</h2>
        </div>
        <div className="timeline-list">
          {t.education.map((item) => (
            <article className="timeline-item" key={`${item.school}-${item.period}`}>
              <div className="timeline-marker" aria-hidden="true" />
              <div className="timeline-content">
                <div className="timeline-top">
                  <h3>{item.school}</h3>
                  <span className="timeline-period">{item.period}</span>
                </div>
                <p className="timeline-place">{item.degree}</p>
                {item.note ? <p className="education-honor">{item.note}</p> : null}
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="about-block">
        <div className="about-section-label">
          <p className="eyebrow">{t.industryEyebrow}</p>
          <h2>{t.industryTitle}</h2>
        </div>
        <div className="timeline-list">
          {t.industry.map((item) => (
            <article className="timeline-item" key={`${item.company}-${item.period}`}>
              <div className="timeline-marker" aria-hidden="true" />
              <div className="timeline-content">
                <div className="timeline-top">
                  <h3>{item.company}</h3>
                  <span className="timeline-period">
                    {item.period} · {item.location}
                  </span>
                </div>
                <p className="timeline-place">{item.role}</p>
                <p className="timeline-desc">{item.description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="about-block publication-block">
        <div className="about-section-label">
          <p className="eyebrow">{t.selectedWorkEyebrow}</p>
          <h2>{t.publicationsTitle}</h2>
        </div>
        <div className="publication-list">
          {profile.publications.map((publication) => (
            <article className="publication-item" key={`${publication.year}-${publication.title}`}>
              <div className="publication-year">{publication.year}</div>
              <div className="publication-main">
                <h3>{publication.title}</h3>
                <p className="publication-authors">{renderAuthors(publication.authors)}</p>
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
    </div>
  );
}
