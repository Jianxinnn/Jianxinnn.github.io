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

function getLocalizedText(lang: "en" | "zh", en: string, zh?: string): string {
  return lang === "zh" && zh ? zh : en;
}

export function ProjectsView({ projects }: ProjectsViewProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].projects;
  const [filter, setFilter] = useState<FilterValue>("all");

  const hasResearch = projects.some((item) => item.category === "research");
  const hasSoftware = projects.some((item) => item.category === "software");
  const showFilters = hasResearch && hasSoftware;

  const visibleProjects =
    filter === "all"
      ? projects
      : projects.filter((item) => item.category === filter);

  const featuredProjects = visibleProjects.filter((item) => item.featured);
  const remainingResearch = visibleProjects.filter(
    (item) => !item.featured && item.category === "research"
  );
  const remainingSoftware = visibleProjects.filter(
    (item) => !item.featured && item.category === "software"
  );

  return (
    <div className="projects-page">
      <header className="projects-header">
        <div className="projects-header-top">
          <div>
            <p className="eyebrow">{t.eyebrow}</p>
            <h1>{t.title}</h1>
            <p className="projects-desc">{t.desc}</p>
          </div>

          {showFilters ? (
            <div
              aria-label={lang === "zh" ? "项目分类筛选" : "Filter projects"}
              className="projects-filter"
              role="tablist"
            >
              {(["all", "research", "software"] as const).map((key) => {
                const count =
                  key === "all"
                    ? projects.length
                    : projects.filter((item) => item.category === key).length;
                const isActive = filter === key;

                return (
                  <button
                    aria-selected={isActive}
                    className={
                      isActive ? "projects-filter-btn is-active" : "projects-filter-btn"
                    }
                    key={key}
                    onClick={() => setFilter(key)}
                    role="tab"
                    type="button"
                  >
                    <span>{t.filters[key]}</span>
                    <span className="projects-filter-count">{count}</span>
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
      </header>

      {/* Flagship Editorial Showcase */}
      {featuredProjects.length ? (
        <div className="projects-showcase-stack">
          {featuredProjects.map((project, index) => {
            const primaryLink = project.links[0];
            const secondaryLinks = project.links.slice(1);
            const title = getLocalizedText(lang, project.title, project.titleZh);
            const subtitle = project.subtitle
              ? getLocalizedText(lang, project.subtitle, project.subtitleZh)
              : "";
            const tagline = getLocalizedText(lang, project.tagline, project.taglineZh);
            const ctaLabel = project.ctaLabel
              ? getLocalizedText(lang, project.ctaLabel, project.ctaLabelZh)
              : t.visitLabel;
            const imageCaption = project.imageCaption
              ? getLocalizedText(lang, project.imageCaption, project.imageCaptionZh)
              : "";
            const statusText = project.status
              ? t.statusLabels[project.status] ?? project.status
              : "";

            return (
              <article className="project-showcase" key={project.slug}>
                <div className="project-showcase-copy">
                  <div className="project-showcase-kicker">
                    <span className="project-showcase-index">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    {statusText ? (
                      <>
                        <span aria-hidden="true" className="project-showcase-sep">
                          ·
                        </span>
                        <span
                          className={`project-showcase-status${
                            project.status === "live" ? " is-live" : ""
                          }`}
                        >
                          {project.status === "live" ? (
                            <span aria-hidden="true" className="project-live-dot" />
                          ) : null}
                          <span>{statusText}</span>
                        </span>
                      </>
                    ) : null}
                    <span aria-hidden="true" className="project-showcase-sep">
                      ·
                    </span>
                    <span className="project-showcase-year">{project.year}</span>
                  </div>

                  <div className="project-showcase-title-block">
                    <h2>
                      {primaryLink ? (
                        <a
                          href={primaryLink.href}
                          rel="noopener noreferrer"
                          target="_blank"
                        >
                          {title}
                        </a>
                      ) : (
                        title
                      )}
                    </h2>
                    {subtitle ? (
                      <p className="project-showcase-sub">{subtitle}</p>
                    ) : null}
                  </div>

                  <p className="project-showcase-lead">{tagline}</p>

                  {project.metrics?.length ? (
                    <dl className="project-metrics">
                      {project.metrics.map((metric) => (
                        <div className="project-metric" key={metric.label}>
                          <dt>{getLocalizedText(lang, metric.label, metric.labelZh)}</dt>
                          <dd>{metric.value}</dd>
                        </div>
                      ))}
                    </dl>
                  ) : null}

                  {project.highlights?.length ? (
                    <ul className="project-highlights">
                      {project.highlights.map((item) => (
                        <li key={item.title}>
                          <span
                            className={`project-highlight-title${
                              lang === "en" ? " is-en" : ""
                            }`}
                          >
                            {getLocalizedText(lang, item.title, item.titleZh)}
                            {lang === "zh" ? "：" : ": "}
                          </span>
                          <span>
                            {getLocalizedText(lang, item.detail, item.detailZh)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : null}

                  {primaryLink ? (
                    <div className="project-showcase-actions">
                      <a
                        className="project-primary-cta"
                        href={primaryLink.href}
                        rel="noopener noreferrer"
                        target="_blank"
                      >
                        <span>{ctaLabel}</span>
                        <ArrowUpRight aria-hidden="true" size={14} strokeWidth={2} />
                      </a>
                      {project.domain ? (
                        <a
                          className="project-domain-link"
                          href={primaryLink.href}
                          rel="noopener noreferrer"
                          target="_blank"
                        >
                          {project.domain}
                        </a>
                      ) : null}
                      {secondaryLinks.map((link) => (
                        <a
                          className="publication-link"
                          href={link.href}
                          key={`${link.label}-${link.href}`}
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

                {project.image ? (
                  <figure className="project-showcase-visual">
                    {primaryLink ? (
                      <a
                        aria-label={`${title} (${project.domain ?? primaryLink.href})`}
                        className="project-browser"
                        href={primaryLink.href}
                        rel="noopener noreferrer"
                        target="_blank"
                      >
                        <div aria-hidden="true" className="project-browser-bar">
                          <span className="project-browser-dots">
                            <span />
                            <span />
                            <span />
                          </span>
                          <span className="project-browser-url">
                            {project.domain ?? primaryLink.href}
                          </span>
                          <ArrowUpRight
                            className="project-browser-arrow"
                            size={12}
                            strokeWidth={1.9}
                          />
                        </div>
                        <div className="project-browser-screen">
                          <img
                            alt={`${title} interface preview`}
                            decoding="async"
                            fetchPriority="high"
                            height={project.imageHeight ?? 743}
                            src={project.image}
                            width={project.imageWidth ?? 1012}
                          />
                        </div>
                      </a>
                    ) : (
                      <div className="project-browser">
                        <div className="project-browser-screen">
                          <img
                            alt={`${title} interface preview`}
                            decoding="async"
                            height={project.imageHeight ?? 743}
                            src={project.image}
                            width={project.imageWidth ?? 1012}
                          />
                        </div>
                      </div>
                    )}
                    {imageCaption ? (
                      <figcaption className="project-browser-caption">
                        {imageCaption}
                      </figcaption>
                    ) : null}
                  </figure>
                ) : null}
              </article>
            );
          })}
        </div>
      ) : null}

      {/* Additional Research Projects (renders automatically when added) */}
      {remainingResearch.length ? (
        <section className="projects-section">
          <div className="about-sec-head">
            <h2>{t.researchTitle}</h2>
            <span className="about-sec-meta">{remainingResearch.length}</span>
          </div>
          <p className="projects-section-desc">{t.researchSubtitle}</p>

          <div className="projects-research-list">
            {remainingResearch.map((project, index) => {
              const showYear =
                index === 0 ||
                remainingResearch[index - 1]?.year !== project.year;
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
        </section>
      ) : null}

      {/* Additional Software Projects (renders automatically when added) */}
      {remainingSoftware.length ? (
        <section className="projects-section">
          <div className="about-sec-head">
            <h2>{t.softwareTitle}</h2>
            <span className="about-sec-meta">{remainingSoftware.length}</span>
          </div>
          <p className="projects-section-desc">{t.softwareSubtitle}</p>

          <div className="projects-software-grid">
            {remainingSoftware.map((project) => {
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
        </section>
      ) : null}
    </div>
  );
}
