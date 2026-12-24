export type ProjectCategory = "research" | "software";

export type ProjectStatus =
  | "active"
  | "live"
  | "published"
  | "open-source"
  | "internal"
  | "in-progress";

export type ProjectMetric = {
  value: string;
  label: string;
  labelZh: string;
};

export type ProjectHighlight = {
  title: string;
  titleZh: string;
  detail: string;
  detailZh: string;
};

export type Project = {
  slug: string;
  category: ProjectCategory;
  featured?: boolean;
  year: string;
  status?: ProjectStatus;
  title: string;
  titleZh?: string;
  subtitle?: string;
  subtitleZh?: string;
  tagline: string;
  taglineZh?: string;
  summary?: string;
  summaryZh?: string;
  domain?: string;
  meta?: string;
  metaZh?: string;
  metrics?: ProjectMetric[];
  highlights?: ProjectHighlight[];
  image?: string;
  imageWidth?: number;
  imageHeight?: number;
  imageCaption?: string;
  imageCaptionZh?: string;
  ctaLabel?: string;
  ctaLabelZh?: string;
  links: Array<{
    label: string;
    href: string;
  }>;
};

export const projects: Project[] = [
  {
    slug: "pharmabrief",
    category: "software",
    featured: true,
    year: "2026",
    status: "live",
    title: "PharmaBrief",
    titleZh: "药研速递",
    subtitle: "药研速递 · Daily Literature",
    subtitleZh: "PharmaBrief · 每日文献",
    tagline:
      "A daily literature briefing platform for pharmacy and life sciences—tracking CNS family journals, major chemistry and pharmacology publishers, and preprints with curated digests and source evidence.",
    taglineZh:
      "面向药学与生命科学方向的每日文献速递平台，持续追踪 CNS 主子刊、主流化学与药学期刊及预印本，提供日/周/月导读、分学科专栏与原文证据溯源。",
    domain: "cns.jxtang.tech",
    meta: "Web App · Bilingual",
    metaZh: "Web 应用 · 中英双语",
    metrics: [
      { value: "412+", label: "Journals", labelZh: "覆盖期刊" },
      { value: "89", label: "Preprint topics", labelZh: "预印本学科" },
      { value: "1M+", label: "Indexed papers", labelZh: "收录文献" }
    ],
    highlights: [
      {
        title: "Daily, Weekly & Monthly Guides",
        titleZh: "多周期文献导读",
        detail: "15 curated columns across drug discovery, proteins, chemistry, and medicine.",
        detailZh: "按日/周/月自动成刊，涵盖药物发现、蛋白结构、化学合成等 15 个学科专栏。"
      },
      {
        title: "Evidence-Backed Summaries",
        titleZh: "要点提炼与证据溯源",
        detail: "Concise key takeaways with impact factor, source evidence excerpts, and DOI links.",
        detailZh: "提供精简要点、期刊影响因子、原文关键证据片段及一键直达原始文献。"
      },
      {
        title: "Journals Directory & Full Search",
        titleZh: "期刊目录与百万库检索",
        detail: "Search 1M+ papers by title, author, or direction with bilingual UI and reading themes.",
        detailZh: "支持按方向筛选 412+ 期刊、百万级文献全文检索，以及中英切换与阅读主题定制。"
      }
    ],
    image: "/assets/projects/pharmabrief-preview.webp",
    imageWidth: 1012,
    imageHeight: 743,
    imageCaption:
      "Daily research guide · CNS & family journals, 412+ tracked titles, and bilingual reader controls.",
    imageCaptionZh:
      "每日导读主界面 · 覆盖 CNS 主子刊与 412+ 期刊，支持中英双语切换与阅读主题定制。",
    ctaLabel: "Visit PharmaBrief",
    ctaLabelZh: "访问药研速递",
    links: [
      {
        label: "Live",
        href: "https://cns.jxtang.tech"
      }
    ]
  }
];
