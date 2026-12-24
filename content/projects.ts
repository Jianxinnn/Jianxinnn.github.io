export type ProjectCategory = "research" | "software";

export type Project = {
  slug: string;
  category: ProjectCategory;
  year: string;
  title: string;
  titleZh?: string;
  subtitle?: string;
  subtitleZh?: string;
  summary: string;
  summaryZh?: string;
  meta?: string;
  metaZh?: string;
  image?: string;
  imageWidth?: number;
  imageHeight?: number;
  links: Array<{
    label: string;
    href: string;
  }>;
};

export const projects: Project[] = [
  {
    slug: "pharmabrief",
    category: "software",
    year: "2026",
    title: "PharmaBrief",
    titleZh: "药研速递",
    subtitle: "药研速递",
    subtitleZh: "PharmaBrief",
    summary:
      "A daily literature briefing web app for pharmacy and life sciences, tracking CNS family journals alongside 400+ major journals and preprints with daily, weekly, and monthly digests, discipline columns, and source evidence.",
    summaryZh:
      "面向药学与生命科学方向的每日文献速递，持续追踪 CNS 主子刊与 400 余种主流期刊及预印本，提供日/周/月导读、分学科专栏与原文证据溯源。",
    meta: "Web App · 412+ journals · 1M+ papers · Bilingual",
    metaZh: "Web 应用 · 412+ 期刊 · 1M+ 文献 · 中英双语",
    image: "/assets/projects/pharmabrief-preview.webp",
    imageWidth: 1012,
    imageHeight: 606,
    links: [
      {
        label: "cns.jxtang.tech",
        href: "https://cns.jxtang.tech"
      }
    ]
  }
];
