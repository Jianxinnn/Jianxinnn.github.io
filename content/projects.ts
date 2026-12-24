export type ProjectCategory = "research" | "software";

export type ProjectStatus = "active" | "published" | "open-source" | "in-progress";

export type Project = {
  slug: string;
  category: ProjectCategory;
  year: string;
  status?: ProjectStatus;
  title: string;
  titleZh?: string;
  tagline: string;
  taglineZh?: string;
  summary?: string;
  summaryZh?: string;
  meta?: string;
  metaZh?: string;
  tags?: string[];
  image?: string;
  links: Array<{
    label: string;
    href: string;
  }>;
};

/**
 * Add your research and software projects here.
 *
 * Example research entry:
 * {
 *   slug: "my-protein-model",
 *   category: "research",
 *   year: "2026",
 *   status: "open-source",
 *   title: "Project Name",
 *   titleZh: "项目中文名",
 *   tagline: "One-line summary of the scientific problem and method.",
 *   taglineZh: "一句话概括科学问题与核心方法。",
 *   meta: "Journal / Preprint / Framework",
 *   tags: ["protein design", "enzyme engineering"],
 *   links: [
 *     { label: "Paper", href: "https://..." },
 *     { label: "Code", href: "https://github.com/..." }
 *   ]
 * }
 *
 * Example software entry:
 * {
 *   slug: "my-research-tool",
 *   category: "software",
 *   year: "2026",
 *   status: "active",
 *   title: "Tool Name",
 *   titleZh: "工具中文名",
 *   tagline: "One-line description of what workflow pain point it solves.",
 *   taglineZh: "一句话概括解决的科研/效率痛点。",
 *   meta: "Web App / CLI / Python",
 *   image: "/assets/projects/tool-preview.webp",
 *   links: [
 *     { label: "Live", href: "https://..." },
 *     { label: "GitHub", href: "https://github.com/..." }
 *   ]
 * }
 */
export const projects: Project[] = [];
