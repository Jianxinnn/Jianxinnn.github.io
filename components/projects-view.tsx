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

function getLocalized(lang: "en" | "zh", en: string, zh?: string) {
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

  return (
    <div className="projects-page">
      <header className="projects-header">
        <div className="projects-header-row">
          <div>
            <h1>{t.title}</h1>
            <p className="projects-desc">{t.desc}</p>
          </div>

          {showFilters ? (
            <div
              aria-label={lang === "zh" ? "项目分类" : "Filter projects"}
              className="projects-filter"
              role="tablist"
            >
              {(["all", "research", "software"] as const).map((key) => {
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
                    {t.filters[key]}
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
      </header>

      <div className="projects-feed">
        {visibleProjects.map((project) => {
          const title = getLocalized(lang, project.title, project.titleZh);
          const subtitle = project.subtitle
            ? getLocalized(lang, project.subtitle, project.subtitleZh)
            : "";
          const summary = getLocalized(lang, project.summary, project.summaryZh);
          const meta = project.meta
            ? getLocalized(lang, project.meta, project.metaZh)
            : "";
          const primaryLink = project.links[0];

          return (
            <article className="project-entry" key={project.slug}>
              <div className="project-entry-head">
                <div className="project-entry-title-group">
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
                    <span className="project-entry-sub">{subtitle}</span>
                  ) : null}
                </div>

                {project.links.length ? (
                  <div className="project-entry-links">
                    {project.links.map((link, idx) => (
                      <Fragment key={`${link.label}-${link.href}`}>
                        {idx > 0 ? (
                          <span aria-hidden="true" className="publication-sep">
                            ·
                          </span>
                        ) : null}
                        <a
                          className="project-entry-link"
                          href={link.href}
                          rel="noopener noreferrer"
                          target="_blank"
                        >
                          <span>{translateLinkLabel(link.label, lang)}</span>
                          <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
                        </a>
                      </Fragment>
                    ))}
                  </div>
                ) : null}
              </div>

              <p className="project-entry-summary">{summary}</p>

              <p className="project-entry-meta">
                <span>{project.year}</span>
                {meta ? (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{meta}</span>
                  </>
                ) : null}
              </p>

              {project.image ? (
                primaryLink ? (
                  <a
                    aria-label={`${title} (${primaryLink.label})`}
                    className="project-plate"
                    href={primaryLink.href}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    <img
                      alt={`${title} interface`}
                      decoding="async"
                      fetchPriority="high"
                      height={project.imageHeight ?? 606}
                      src={project.image}
                      width={project.imageWidth ?? 1012}
                    />
                  </a>
                ) : (
                  <div className="project-plate">
                    <img
                      alt={`${title} interface`}
                      decoding="async"
                      height={project.imageHeight ?? 606}
                      src={project.image}
                      width={project.imageWidth ?? 1012}
                    />
                  </div>
                )
              ) : null}
            </article>
          );
        })}
      </div>
    </div>
  );
}
