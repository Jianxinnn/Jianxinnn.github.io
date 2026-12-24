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
        {visibleProjects.map((project, index) => {
          const showYear =
            index === 0 || visibleProjects[index - 1]?.year !== project.year;
          const title = getLocalized(lang, project.title, project.titleZh);
          const subtitle = project.subtitle
            ? getLocalized(lang, project.subtitle, project.subtitleZh)
            : "";
          const summary = getLocalized(lang, project.summary, project.summaryZh);
          const meta = project.meta
            ? getLocalized(lang, project.meta, project.metaZh)
            : "";
          const primaryLink = project.links[0];
          const hasImage = Boolean(project.image);

          return (
            <article
              className={`project-row${hasImage ? " has-thumb" : ""}${
                showYear ? " is-year-start" : ""
              }`}
              key={project.slug}
            >
              <div className="project-row-year">{showYear ? project.year : ""}</div>

              <div className="project-row-copy">
                <div className="project-row-title-line">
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
                    <span className="project-row-sub">{subtitle}</span>
                  ) : null}
                </div>

                <p className="project-row-summary">{summary}</p>

                <div className="project-row-foot">
                  {meta ? <span className="project-row-meta">{meta}</span> : null}
                  {project.links.map((link, idx) => (
                    <Fragment key={`${link.label}-${link.href}`}>
                      {meta || idx > 0 ? (
                        <span aria-hidden="true" className="publication-sep">
                          ·
                        </span>
                      ) : null}
                      <a
                        className="project-row-link"
                        href={link.href}
                        rel="noopener noreferrer"
                        target="_blank"
                      >
                        <span>{translateLinkLabel(link.label, lang)}</span>
                        <ArrowUpRight aria-hidden="true" size={11.5} strokeWidth={1.9} />
                      </a>
                    </Fragment>
                  ))}
                </div>
              </div>

              {project.image ? (
                primaryLink ? (
                  <a
                    aria-label={`${title} (${primaryLink.label})`}
                    className="project-row-thumb"
                    href={primaryLink.href}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    <img
                      alt={`${title} preview`}
                      decoding="async"
                      fetchPriority="high"
                      height={project.imageHeight ?? 606}
                      src={project.image}
                      width={project.imageWidth ?? 1012}
                    />
                  </a>
                ) : (
                  <div className="project-row-thumb">
                    <img
                      alt={`${title} preview`}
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
