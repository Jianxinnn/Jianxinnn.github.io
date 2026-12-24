"use client";

import Link from "next/link";
import { ArrowUpRight, BookOpen, Mail, MapPin } from "lucide-react";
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
            <div className="about-portrait-frame">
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
              <h1>
                <span>{displayName}</span>
                <span className="about-rail-altname">
                  {lang === "zh" ? secondaryName : `(${secondaryName})`}
                </span>
              </h1>
              <p className="about-rail-affil">{t.affiliation}</p>
              <p className="about-rail-field">{t.fieldTag}</p>
            </div>

            <div className="about-rail-links">
              <span className="about-rail-item">
                <span className="about-rail-icon">
                  <MapPin aria-hidden="true" size={14} strokeWidth={1.9} />
                </span>
                <span>{t.location}</span>
              </span>
              <a className="about-rail-item" href={`mailto:${profile.email}`}>
                <span className="about-rail-icon">
                  <Mail aria-hidden="true" size={14} strokeWidth={1.9} />
                </span>
                <span>{profile.email}</span>
              </a>
              {scholarLink ? (
                <a
                  className="about-rail-item"
                  href={scholarLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <span className="about-rail-icon is-scholar">
                    <GoogleScholarIcon size={15} />
                  </span>
                  <span>Google Scholar</span>
                </a>
              ) : null}
              {githubLink ? (
                <a
                  className="about-rail-item"
                  href={githubLink.href}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  <span className="about-rail-icon">
                    <GitHubIcon size={14} />
                  </span>
                  <span>GitHub</span>
                </a>
              ) : null}
              <Link className="about-rail-item" href="/blog">
                <span className="about-rail-icon">
                  <BookOpen aria-hidden="true" size={14} strokeWidth={1.9} />
                </span>
                <span>{t.writingLabel}</span>
              </Link>
            </div>

            <nav
              aria-label={lang === "zh" ? "页面导览" : "On this page"}
              className="about-rail-nav"
            >
              {t.nav.map((item) => (
                <a href={`#${item.id}`} key={item.id}>
                  <span className="about-rail-nav-idx">{item.index}</span>
                  <span>{item.label}</span>
                </a>
              ))}
            </nav>

            <p className="about-rail-note">{t.collabNote}</p>
          </div>
        </aside>

        {/* Right Compact Content Column */}
        <div className="about-content">
          <section className="about-section is-intro" id="overview">
            <div className="about-bio-stack">
              {lang === "zh" ? (
                <p className="about-bio-text">
                  <strong>唐建新</strong>，现为
                  <a
                    className="about-inline-link"
                    href={t.ecnuUrl}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    华东师范大学
                  </a>
                  药学博士在读，入选 <strong>{t.honorProgram}</strong>
                  ；此前于
                  <a
                    className="about-inline-link"
                    href={t.ecustUrl}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    华东理工大学
                  </a>
                  获生物与医药硕士学位。
                </p>
              ) : (
                <p className="about-bio-text">
                  I am <strong>Jianxin Tang</strong>, a Ph.D. candidate in Pharmacy at{" "}
                  <a
                    className="about-inline-link"
                    href={t.ecnuUrl}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    East China Normal University
                  </a>{" "}
                  (ECNU) and a recipient of the{" "}
                  <strong>{t.honorProgram}</strong>. Previously, I earned my M.S. in
                  Biology and Medicine from{" "}
                  <a
                    className="about-inline-link"
                    href={t.ecustUrl}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    East China University of Science and Technology
                  </a>{" "}
                  (ECUST).
                </p>
              )}

              <p className="about-bio-lead">{t.researchLead}</p>
            </div>

            <ul
              aria-label={lang === "zh" ? "研究方向" : "Research focus"}
              className="about-focus-list"
            >
              {t.focusLines.map((item) => (
                <li key={item.label}>
                  <span
                    className={`about-focus-label${lang === "en" ? " is-en" : ""}`}
                  >
                    {item.label}
                    {lang === "zh" ? "：" : ": "}
                  </span>
                  <span>{item.detail}</span>
                </li>
              ))}
            </ul>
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
              {profile.publications.map((publication, index) => {
                const showYear =
                  index === 0 ||
                  profile.publications[index - 1]?.year !== publication.year;
                const primaryHref = publication.links[0]?.href;

                return (
                  <article
                    className={`publication-item${showYear ? " is-year-start" : ""}`}
                    key={`${publication.year}-${publication.title}`}
                  >
                    <div className="publication-year">
                      {showYear ? publication.year : ""}
                    </div>
                    <div className="publication-main">
                      <h3>
                        {primaryHref ? (
                          <a
                            href={primaryHref}
                            rel="noopener noreferrer"
                            target="_blank"
                          >
                            {publication.title}
                          </a>
                        ) : (
                          publication.title
                        )}
                      </h3>
                      <p className="publication-authors">
                        {renderAuthors(publication.authors)}
                      </p>
                      <div className="publication-meta-line">
                        <span className="publication-venue">
                          {publication.venue}
                        </span>
                        {publication.links.map((link) => (
                          <Fragment key={link.label}>
                            <span aria-hidden="true" className="publication-sep">
                              ·
                            </span>
                            <a
                              className="publication-link"
                              href={link.href}
                              rel="noopener noreferrer"
                              target="_blank"
                            >
                              <span>{translateLinkLabel(link.label, lang)}</span>
                              <ArrowUpRight
                                aria-hidden="true"
                                size={11}
                                strokeWidth={1.9}
                              />
                            </a>
                          </Fragment>
                        ))}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>

          <section className="about-section" id="education">
            <div className="about-sec-head">
              <h2>{t.educationTitle}</h2>
            </div>
            <div className="about-record-list">
              {t.education.map((item) => (
                <article
                  className="about-record"
                  key={`${item.school}-${item.period}`}
                >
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
                <article
                  className="about-record"
                  key={`${item.company}-${item.period}`}
                >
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
