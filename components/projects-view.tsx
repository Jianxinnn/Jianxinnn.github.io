"use client";

import { ArrowUpRight } from "lucide-react";
import { Fragment, useState } from "react";
import { useLanguage } from "@/components/language-provider";
import type { Project, ProjectCategory } from "@/content/projects";
import { translateLinkLabel, uiCopy } from "@/lib/i18n";

type FilterValue = "all" | ProjectCategory;

type ProjectsViewProps = {
  projects: Project[];
};

function getLocalizedText(
  lang: "en" | "zh",
  en: string,
  zh?: string
): string {
  return lang === "zh" && zh ? zh : en;
}

export function ProjectsView({ projects }: ProjectsViewProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].projects;
  const [filter, setFilter] = useState<FilterValue>("all");

  const researchProjects = projects.filter((item) => item.category === "research");
  const softwareProjects = projects.filter((item) => item.category === "software");

  const showResearch = filter === "all" || filter === "research";
  const showSoftware = filter === "all" || filter === "software";

  const hasAny = projects.length > 0;

  return (
    <div className="projects-page">
      <header className="projects-header">
        <div className="projects-header-top">
          <div>
            <p className="eyebrow">{t.eyebrow}</p>
            <h1>{t.title}</h1>
            <p className="projects-desc">{t.desc}</p>
          </div>

          <div
            aria-label={lang === "zh" ? "项目分类筛选" : "Filter projects"}
            className="projects-filter"
            role="tablist"
          >
            {(["all", "research", "software"] as const).map((key) => {
              const count =
                key === "all"
                  ? projects.length
                  : key === "research"
                    ? researchProjects.length
                    : softwareProjects.length;
              const isActive = filter === key;

              return (
                <button
                  aria-selected={isActive}
                  className={isActive ? "projects-filter-btn is-active" : "projects-filter-btn"}
                  key={key}
                  onClick={() => setFilter(key)}
                  role="tab"
                  type="button"
                >
                  <span>{t.filters[key]}</span>
                  {count > 0 ? <span className="projects-filter-count">{count}</span> : null}
                </button>
              );
            })}
          </div>
        </div>
      </header>

      {!hasAny ? (
        <div className="projects-sections">
          {showResearch ? (
            <section className="projects-section">
              <div className="about-sec-head">
                <h2>{t.researchTitle}</h2>
              </div>
              <p className="projects-section-desc">{t.researchSubtitle}</p>
              <p className="projects-empty-inline">{t.emptyResearch}</p>
            </section>
          ) : null}

          {showSoftware ? (
            <section className="projects-section">
              <div className="about-sec-head">
                <h2>{t.softwareTitle}</h2>
              </div>
              <p className="projects-section-desc">{t.softwareSubtitle}</p>
              <p className="projects-empty-inline">{t.emptySoftware}</p>
            </section>
          ) : null}
        </div>
      ) : (
        <div className="projects-sections">
          {showResearch ? (
            <section className="projects-section">
              <div className="about-sec-head">
                <h2>{t.researchTitle}</h2>
                <span className="about-sec-meta">{researchProjects.length}</span>
              </div>
              <p className="projects-section-desc">{t.researchSubtitle}</p>

              {researchProjects.length ? (
                <div className="projects-research-list">
                  {researchProjects.map((project, index) => {
                    const showYear =
                      index === 0 ||
                      researchProjects[index - 1]?.year !== project.year;
                    const primaryHref = project.links[0]?.href;
                    const title = getLocalizedText(lang, project.title, project.titleZh);
                    const tagline = getLocalizedText(lang, project.tagline, project.taglineZh);
                    const summary = project.summary
                      ? getLocalizedText(lang, project.summary, project.summaryZh)
                      : "";
                    const meta = project.meta
                      ? getLocalizedText(lang, project.meta, project.metaZh)
                      : "";

                    return (
                      <article
                        className={`project-research-row${showYear ? " is-year-start" : ""}`}
                        key={project.slug}
                      >
                        <div className="project-year">{showYear ? project.year : ""}</div>
                        <div className="project-body">
                          <div className="project-title-line">
                            <h3>
                              {primaryHref ? (
                                <a
                                  href={primaryHref}
                                  rel="noopener noreferrer"
                                  target="_blank"
                                >
                                  {title}
                                </a>
                              ) : (
                                title
                              )}
                            </h3>
                            {project.status ? (
                              <span className="project-status">
                                {t.statusLabels[project.status] ?? project.status}
                              </span>
                            ) : null}
                          </div>
                          <p className="project-tagline">{tagline}</p>
                          {summary ? <p className="project-summary">{summary}</p> : null}
                          <div className="project-meta-line">
                            {meta ? <span className="project-meta-text">{meta}</span> : null}
                            {project.links.map((link, linkIdx) => (
                              <Fragment key={`${link.label}-${link.href}`}>
                                {meta || linkIdx > 0 ? (
                                  <span aria-hidden="true" className="publication-sep">
                                    ·
                                  </span>
                                ) : null}
                                <a
                                  className="publication-link"
                                  href={link.href}
                                  rel="noopener noreferrer"
                                  target="_blank"
                                >
                                  <span>{translateLinkLabel(link.label, lang)}</span>
                                  <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.9} />
                                </a>
                              </Fragment>
                            ))}
                          </div>
                        </div>
                      </article>
                    );
                  })}
                </div>
              ) : (
                <p className="projects-empty-inline">{t.emptyResearch}</p>
              )}
            </section>
          ) : null}

          {showSoftware ? (
            <section className="projects-section">
              <div className="about-sec-head">
                <h2>{t.softwareTitle}</h2>
                <span className="about-sec-meta">{softwareProjects.length}</span>
              </div>
              <p className="projects-section-desc">{t.softwareSubtitle}</p>

              {softwareProjects.length ? (
                <div className="projects-software-grid">
                  {softwareProjects.map((project) => {
                    const primaryHref = project.links[0]?.href;
                    const title = getLocalizedText(lang, project.title, project.titleZh);
                    const tagline = getLocalizedText(lang, project.tagline, project.taglineZh);
                    const summary = project.summary
                      ? getLocalizedText(lang, project.summary, project.summaryZh)
                      : "";
                    const meta = project.meta
                      ? getLocalizedText(lang, project.meta, project.metaZh)
                      : "";

                    return (
                      <article className="project-software-card" key={project.slug}>
                        {project.image ? (
                          <div className="project-software-thumb">
                            <img alt={title} decoding="async" loading="lazy" src={project.image} />
                          </div>
                        ) : null}
                        <div className="project-software-head">
                          <span className="project-year">{project.year}</span>
                          {project.status ? (
                            <span className="project-status">
                              {t.statusLabels[project.status] ?? project.status}
                            </span>
                          ) : null}
                        </div>
                        <h3>
                          {primaryHref ? (
                            <a
                              href={primaryHref}
                              rel="noopener noreferrer"
                              target="_blank"
                            >
                              {title}
                            </a>
                          ) : (
                            title
                          )}
                        </h3>
                        <p className="project-tagline">{tagline}</p>
                        {summary ? <p className="project-summary">{summary}</p> : null}
                        <div className="project-meta-line">
                          {meta ? <span className="project-meta-text">{meta}</span> : null}
                          {project.links.map((link, linkIdx) => (
                            <Fragment key={`${link.label}-${link.href}`}>
                              {meta || linkIdx > 0 ? (
                                <span aria-hidden="true" className="publication-sep">
                                  ·
                                </span>
                              ) : null}
                              <a
                                className="publication-link"
                                href={link.href}
                                rel="noopener noreferrer"
                                target="_blank"
                              >
                                <span>{translateLinkLabel(link.label, lang)}</span>
                                <ArrowUpRight aria-hidden="true" size={11} strokeWidth={1.9} />
                              </a>
                            </Fragment>
                          ))}
                        </div>
                      </article>
                    );
                  })}
                </div>
              ) : (
                <p className="projects-empty-inline">{t.emptySoftware}</p>
              )}
            </section>
          ) : null}
        </div>
      )}
    </div>
  );
}
