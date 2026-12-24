"use client";

import { ArrowDownRight, ArrowUpRight, Mail, MapPin } from "lucide-react";
import { Fragment, type MouseEvent, useEffect, useState } from "react";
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

const SECTION_IDS = ["news", "publications", "education", "experience"] as const;

export function AboutView() {
  const { lang } = useLanguage();
  const displayName = uiCopy[lang].name;
  const secondaryName = lang === "zh" ? profile.name : profile.nameZh;
  const t = uiCopy[lang].about;
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");
  const [activeSection, setActiveSection] = useState<string>("news");
  const [highlightedPub, setHighlightedPub] = useState<string | null>(null);

  useEffect(() => {
    function updateActiveFromScroll() {
      const scrollBottom = window.scrollY + window.innerHeight;
      const docHeight = document.documentElement.scrollHeight;
      if (docHeight - scrollBottom < 36) {
        setActiveSection("experience");
        return;
      }

      if (window.scrollY < 48) {
        setActiveSection("news");
        return;
      }

      let current: string = "news";
      for (const id of SECTION_IDS) {
        const el = document.getElementById(id);
        if (!el) continue;
        if (el.getBoundingClientRect().top <= 130) {
          current = id;
        }
      }
      setActiveSection(current);
    }

    updateActiveFromScroll();
    window.addEventListener("scroll", updateActiveFromScroll, { passive: true });
    return () => window.removeEventListener("scroll", updateActiveFromScroll);
  }, []);

  useEffect(() => {
    if (!highlightedPub) return;
    const timer = window.setTimeout(() => setHighlightedPub(null), 1800);
    const clearOnPointer = () => setHighlightedPub(null);
    window.addEventListener("pointerdown", clearOnPointer, { passive: true });

    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("pointerdown", clearOnPointer);
    };
  }, [highlightedPub]);

  function handleSectionJump(event: MouseEvent<HTMLAnchorElement>, id: string) {
    event.preventDefault();
    setActiveSection(id);
    if (id === "news") {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    const target = document.getElementById(id);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function handlePubJump(event: MouseEvent<HTMLAnchorElement>, pubId: string) {
    event.preventDefault();
    const target = document.getElementById(pubId);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    setHighlightedPub(pubId);
  }

  return (
    <div className="about-page">
      <div className="about-layout">
        {/* Sticky Left Profile Rail */}
        <aside
          className="about-rail"
          aria-label={lang === "zh" ? "个人信息与页面跳转" : "Profile and section navigation"}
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
            </div>

            <div className="about-rail-focus">
              <p className="about-rail-section-label">{t.focusHeading}</p>
              <ul className="about-rail-focus-list">
                {t.focusTopics.map((topic) => (
                  <li key={topic}>{topic}</li>
                ))}
              </ul>
            </div>

            <nav aria-label={t.navHeading} className="about-rail-nav">
              <p className="about-rail-section-label">{t.navHeading}</p>
              <div className="about-rail-nav-list">
                {t.nav.map((item) => (
                  <a
                    className={activeSection === item.id ? "is-active" : undefined}
                    href={`#${item.id}`}
                    key={item.id}
                    onClick={(event) => handleSectionJump(event, item.id)}
                  >
                    <span className="about-rail-nav-idx">{item.index}</span>
                    <span>{item.label}</span>
                  </a>
                ))}
              </div>
            </nav>
          </div>
        </aside>

        {/* Right Compact Content Column */}
        <div className="about-content">
          <section className="about-section is-intro" id="overview">
            {lang === "zh" ? (
              <p className="about-bio-text">
                <strong>我是唐建新</strong>，目前于
                <a
                  className="about-inline-link"
                  href={t.ecnuUrl}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  华东师范大学
                </a>
                攻读药学博士学位。{t.researchSummary}
              </p>
            ) : (
              <p className="about-bio-text">
                I am <strong>Jianxin Tang</strong>, currently pursuing a Ph.D. in
                Pharmacy at{" "}
                <a
                  className="about-inline-link"
                  href={t.ecnuUrl}
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  East China Normal University
                </a>{" "}
                (ECNU). {t.researchSummary}
              </p>
            )}
          </section>

          <section className="about-section" id="news">
            <div className="about-sec-head">
              <h2>{t.newsTitle}</h2>
              <span className="about-sec-meta">2026</span>
            </div>

            <ol className="about-timeline">
              {t.news.map((item, index) => (
                <li
                  className={`about-timeline-item${index === 0 ? " is-latest" : ""}`}
                  key={`${item.date}-${item.highlight}`}
                >
                  <time className="about-timeline-date">{item.date}</time>
                  <span aria-hidden="true" className="about-timeline-axis">
                    <span className="about-timeline-node" />
                  </span>
                  <p className="about-timeline-copy">
                    <span>{item.lead}</span>
                    {item.targetId ? (
                      <a
                        className="about-timeline-jump"
                        href={`#${item.targetId}`}
                        onClick={(event) => handlePubJump(event, item.targetId)}
                      >
                        <em>{item.highlight}</em>
                        <ArrowDownRight aria-hidden="true" size={12} strokeWidth={2} />
                      </a>
                    ) : (
                      <strong>{item.highlight}</strong>
                    )}
                    <span>{item.tail}</span>
                  </p>
                </li>
              ))}
            </ol>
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
                const isTargeted = highlightedPub === publication.id;

                return (
                  <article
                    className={`publication-item${showYear ? " is-year-start" : ""}${
                      isTargeted ? " is-highlighted" : ""
                    }`}
                    id={publication.id}
                    key={publication.id}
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
