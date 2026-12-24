import type { Entry } from "@/content/entries";

export type Language = "en" | "zh";

const categoryTranslations: Record<
  string,
  { description: string; label: string }
> = {
  "Technical explainers": {
    label: "技术解析",
    description: "以清晰直觉、数学推导与图示拆解论文、模型架构与核心算法。"
  },
  "Research systems": {
    label: "科研系统",
    description: "记录生物数据流、科研工具链、自动化实验与可复现工作流。"
  }
};

const sourceTranslations: Record<
  string,
  { description: string; label: string; title: string }
> = {
  original: {
    label: "原创",
    title: "原创文章",
    description: "在本站直接撰写与维护的原创长文与研究记录。"
  },
  translation: {
    label: "翻译",
    title: "翻译与导读",
    description: "标明原作者与原始链接的中文译稿或双语导读。"
  },
  repost: {
    label: "转载",
    title: "转载整理",
    description: "附完整出处说明的转载与二次整理文章。"
  },
  imported: {
    label: "导入",
    title: "导入归档",
    description: "从外部笔记或网页归档导入的文章。"
  }
};

const linkLabelTranslations: Record<string, string> = {
  Article: "论文",
  Paper: "论文",
  Code: "代码",
  PDF: "PDF",
  arXiv: "arXiv"
};

export function translateCategory(label: string, lang: Language) {
  if (lang === "en") return label;
  return categoryTranslations[label]?.label ?? label;
}

export function translateCategoryDescription(
  label: string,
  fallback: string,
  lang: Language
) {
  if (lang === "en") return fallback;
  return categoryTranslations[label]?.description ?? fallback;
}

export function translateSourceStatus(
  status: string,
  fallbackLabel: string,
  lang: Language
) {
  if (lang === "en") return fallbackLabel;
  return sourceTranslations[status]?.label ?? fallbackLabel;
}

export function translateSourceMeta(
  status: string,
  fallbackTitle: string,
  fallbackDesc: string,
  lang: Language
) {
  if (lang === "en") {
    return { title: fallbackTitle, description: fallbackDesc };
  }
  const hit = sourceTranslations[status];
  return hit
    ? { title: hit.title, description: hit.description }
    : { title: fallbackTitle, description: fallbackDesc };
}

export function translateLinkLabel(label: string, lang: Language) {
  if (lang === "en") return label;
  return linkLabelTranslations[label] ?? label;
}

export function translateReadingTime(value: string, lang: Language) {
  if (lang === "en") return value;
  const minMatch = value.match(/^(\d+)\s*min\s*read$/i);
  if (minMatch) return `约 ${minMatch[1]} 分钟`;
  const pageMatch = value.match(/^(\d+)\s*pages?$/i);
  if (pageMatch) return `${pageMatch[1]} 页`;
  if (/^protected$/i.test(value)) return "加密文章";
  return value;
}

export function translateBadge(badge: string, lang: Language) {
  if (lang === "en") return badge;
  if (/^protected$/i.test(badge)) return "加密";
  if (/^translation$/i.test(badge)) return "译稿";
  if (/^bilingual$/i.test(badge)) return "双语";
  return badge;
}

export function formatEntryTypeLocalized(type: Entry["type"], lang: Language) {
  if (lang === "en") {
    const enLabels: Record<Entry["type"], string> = {
      project: "Project",
      note: "Note",
      writing: "Blog",
      reading: "Reading",
      talk: "Talk",
      publication: "Publication"
    };
    return enLabels[type];
  }

  const zhLabels: Record<Entry["type"], string> = {
    project: "项目",
    note: "笔记",
    writing: "博客",
    reading: "阅读",
    talk: "报告",
    publication: "论文"
  };
  return zhLabels[type];
}

function toSafeDate(value: string) {
  return /^\d{4}-\d{2}-\d{2}$/.test(value)
    ? new Date(`${value}T00:00:00Z`)
    : new Date(value);
}

export function formatDateLocalized(value: string, lang: Language) {
  const date = toSafeDate(value);
  if (lang === "zh") {
    return `${date.getUTCFullYear()}年${date.getUTCMonth() + 1}月${date.getUTCDate()}日`;
  }
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC"
  }).format(date);
}

export function formatMonthGroupLocalized(value: string, lang: Language) {
  const date = toSafeDate(value);
  if (lang === "zh") {
    return `${date.getUTCFullYear()}年${date.getUTCMonth() + 1}月`;
  }
  return new Intl.DateTimeFormat("en", {
    month: "long",
    year: "numeric",
    timeZone: "UTC"
  })
    .format(date)
    .toUpperCase();
}

export function formatMonthNameLocalized(monthKey: string, fallback: string, lang: Language) {
  if (lang === "en") return fallback;
  const monthNum = Number(monthKey.split("-")[1]);
  return Number.isFinite(monthNum) && monthNum >= 1 && monthNum <= 12
    ? `${monthNum}月`
    : fallback;
}

export const uiCopy = {
  en: {
    name: "Jianxin Tang",
    skipToContent: "Skip to content",
    nav: {
      "/": "Home",
      "/projects": "Projects",
      "/blog": "Blog",
      "/notes": "Notes",
      "/readings": "Readings",
      "/about": "About"
    } as Record<string, string>,
    footer: {
      about: "About",
      projects: "Projects",
      blog: "Blog",
      notes: "Notes",
      readings: "Readings",
      archive: "Archive",
      rss: "RSS",
      contact: "Contact"
    },
    home: {
      intro:
        "Ph.D. candidate in Pharmacy at ECNU working on AI for Science—protein design and research agents. Notes, open-source tools, and work in progress live here.",
      aboutLink: "About",
      selectedTitle: "Selected writing",
      allPosts: "All posts",
      archive: "Archive",
      recentLog: "Recent log",
      newsTitle: "News",
      moreAbout: "About",
      newsletterKicker: "Newsletter",
      newsletterTitle: "Email updates",
      newsletterDesc:
        "Occasional notes on AI for science, protein design, and new essays.",
      emailPlaceholder: "you@domain.com",
      emailAria: "Email address",
      subscribe: "Subscribe",
      newsletterNote: "Low frequency · Confirm via inbox after subscribing."
    },
    about: {
      affiliation: "Ph.D. Candidate, ECNU",
      location: "Shanghai, China",
      ecnuUrl: "https://english.ecnu.edu.cn/",
      researchSummary:
        "My research centers on AI for Science—combining computational methods with biochemical expertise across protein and enzyme engineering, de novo protein design, protein foundation models, and research agents, with a particular focus on genome editing tools and enzyme catalysis. Feel free to reach out for discussion or collaboration.",
      focusHeading: "Research Focus",
      focusTopics: [
        "Protein & Enzyme Engineering",
        "De Novo Protein Design",
        "Autonomous Research Agents",
        "Protein Foundation Models"
      ],
      navHeading: "Sections",
      nav: [
        { id: "news", index: "01", label: "News" },
        { id: "publications", index: "02", label: "Publications" },
        { id: "education", index: "03", label: "Education" },
        { id: "experience", index: "04", label: "Experience" }
      ],
      newsTitle: "News",
      // Edit items here to add or trim highlights (2–5 concise items recommended).
      news: [
        {
          date: "2026.10",
          lead: "Selected for the ",
          highlight:
            "2026 CAST Young Science and Technology Talent Cultivation Program (Doctoral Track)",
          tail: ".",
          targetId: ""
        }
      ],
      publicationsTitle: "Publications",
      scholarLabel: "Google Scholar",
      educationTitle: "Education",
      education: [
        {
          school: "East China Normal University",
          degree: "Ph.D. Candidate in Pharmacy",
          period: "2023 – 2027",
          note: "CAST Young Science and Technology Talent Cultivation Program (Doctoral Track, 2026)"
        },
        {
          school: "East China University of Science and Technology",
          degree: "M.S. in Biology and Medicine",
          period: "2020 – 2023",
          note: ""
        }
      ],
      industryTitle: "Experience",
      industry: [
        {
          company: "Sinovation Ventures & SyneronTech",
          role: "Algorithm Intern",
          period: "2022.10 – 2023.02",
          location: "Beijing",
          description:
            "Built a large-scale NCBI mRNA CDS corpus, led research on the codon language model CodonESM (zero/few-shot & fine-tuning), and deployed deep-learning models for protein expression prediction."
        },
        {
          company: "BASF",
          role: "Microscopy & Materials Analysis Intern",
          period: "2021.05 – 2021.11",
          location: "Shanghai",
          description:
            "Characterized polymer and catalytic material morphology and interfacial properties via AFM, SEM, confocal microscopy, and BET analysis."
        }
      ]
    },
    blog: {
      eyebrow: "Blog",
      title: "Technical explainers, notes & translations",
      archivePageTitle: (page: number) => `Writing archive · Page ${page}`,
      firstPage: "First page",
      postsCount: (n: number) => `${n} ${n === 1 ? "post" : "posts"}`,
      categoriesCount: (n: number) => `${n} ${n === 1 ? "category" : "categories"}`,
      updatedPrefix: "Updated",
      allPosts: "All posts",
      pageOf: (page: number, total: number) => `Page ${page} of ${total}`,
      archive: "Archive",
      categories: "Categories",
      tags: "Tags",
      sources: "Sources",
      years: "Years",
      searchPlaceholder: "Search posts (中文 / English)…",
      searchAria: "Search blog",
      clearSearch: "Clear search",
      searching: "Searching…",
      noResults: "No matching posts found.",
      searchUnavailable:
        "Search index is unavailable right now (in local dev, run npm run build to generate Pagefind).",
      newer: "Newer",
      older: "Older",
      archiveEyebrow: "Blog archive",
      archiveHeading: "All long-form posts by year and month.",
      archiveDesc:
        "Static archive for scanning older essays, translations, and build logs as the site grows.",
      backToBlog: "Blog",
      categoryEyebrow: "Category",
      tagEyebrow: "Tag",
      tagDesc: (n: number) => `${n} ${n === 1 ? "post" : "posts"} in this topic.`,
      sourceEyebrow: "Source",
      sourceCountSuffix: (n: number) =>
        `${n} ${n === 1 ? "post" : "posts"} in this source group.`
    },
    projects: {
      eyebrow: "Projects",
      title: "Selected work",
      desc: "Software tools and research systems built alongside my academic work.",
      filters: {
        all: "All",
        research: "Research",
        software: "Software"
      },
      researchTitle: "Research & Models",
      researchSubtitle:
        "Scientific models, computational workflows, and open-source paper implementations.",
      softwareTitle: "Software & Tools",
      softwareSubtitle:
        "Standalone applications, utilities, and interactive tools built for everyday research.",
      statusLabels: {
        active: "Active",
        live: "Live",
        published: "Published",
        "open-source": "Open Source",
        internal: "Internal",
        "in-progress": "In Progress"
      } as Record<string, string>,
      visitLabel: "Visit",
      emptyAll:
        "Research projects and software tools are currently being organized and will be listed here soon.",
      emptyResearch: "Research projects will be listed here soon.",
      emptySoftware: "Software tools and applications will be listed here soon."
    },
    notes: {
      eyebrow: "Notes",
      title: "Research notes",
      desc: "Concise notes on mathematical derivations, paper takeaways, and scientific software workflows."
    },
    readings: {
      eyebrow: "Readings",
      title: "Reading index",
      empty: "Curated papers and structured reading notes will be collected here."
    },
    archive: {
      eyebrow: "Archive",
      title: "Chronological index",
      desc: "All writing, notes, and projects grouped by publication month."
    },
    notFound: {
      title: "Page not found",
      desc: "The page you requested does not exist or may have moved. You can jump back to the main index or browse recent posts."
    },
    article: {
      copyLink: "Copy link",
      copied: "Copied",
      updated: "Updated",
      noteLabel: "Note",
      newer: "Newer",
      older: "Older",
      allPrefix: "All",
      top: "Top",
      backToTop: "Back to top",
      onThisPage: "On this page",
      originalPrefix: "Original:",
      originalShort: "Original",
      protectedTitle: "Protected article",
      protectedDesc:
        "Enter the article password to decrypt the text locally in this browser.",
      passwordLabel: "Password",
      passwordPlaceholder: "Enter password",
      showPassword: "Show password",
      hidePassword: "Hide password",
      unlock: "Unlock",
      unlocking: "Unlocking…",
      lock: "Lock",
      unlockedBanner: "Unlocked locally in this browser tab.",
      wrongPassword: "Incorrect password. Please try again.",
      preparing: "Preparing article…"
    }
  },
  zh: {
    name: "唐建新",
    skipToContent: "跳至正文",
    nav: {
      "/": "首页",
      "/projects": "项目",
      "/blog": "博客",
      "/notes": "笔记",
      "/readings": "阅读",
      "/about": "关于"
    } as Record<string, string>,
    footer: {
      about: "关于",
      projects: "项目",
      blog: "博客",
      notes: "笔记",
      readings: "阅读",
      archive: "归档",
      rss: "RSS",
      contact: "联系"
    },
    home: {
      intro:
        "华东师大药学博士在读，专攻 AI for Science，主要做蛋白质设计与科研智能体。这里记录方法笔记、开源工具与个人思考。",
      aboutLink: "关于",
      selectedTitle: "精选文章",
      allPosts: "全部文章",
      archive: "归档",
      recentLog: "近期记录",
      newsTitle: "近期动态",
      moreAbout: "关于",
      newsletterKicker: "邮件订阅",
      newsletterTitle: "更新通知",
      newsletterDesc:
        "不定期分享 AI for Science、蛋白质设计与新发布的文章笔记。",
      emailPlaceholder: "输入你的邮箱地址",
      emailAria: "邮箱地址",
      subscribe: "订阅",
      newsletterNote: "低频推送 · 提交后请在收件箱确认订阅。"
    },
    about: {
      affiliation: "华东师范大学 · 药学博士在读",
      location: "中国 · 上海",
      ecnuUrl: "https://www.ecnu.edu.cn/",
      researchSummary:
        "主要方向为 AI for Science，结合计算方法与生物化学背景，开展蛋白质与酶工程、蛋白从头设计、蛋白基础大模型及科研智能体相关工作，在基因编辑工具与酶催化等方向有较为深入的研究。欢迎通过邮件交流想法或探讨合作。",
      focusHeading: "研究方向",
      focusTopics: [
        "蛋白与酶工程",
        "蛋白从头设计",
        "自主科研智能体",
        "蛋白基础大模型"
      ],
      navHeading: "页面跳转",
      nav: [
        { id: "news", index: "01", label: "动态" },
        { id: "publications", index: "02", label: "发表" },
        { id: "education", index: "03", label: "教育" },
        { id: "experience", index: "04", label: "经历" }
      ],
      newsTitle: "近期动态",
      // 在此增删动态条目（建议保留 2–5 条高含金量节点）
      news: [
        {
          date: "2026.10",
          lead: "入选 ",
          highlight: "2026 年中国科协青年科技人才培育工程博士生专项计划",
          tail: "。",
          targetId: ""
        }
      ],
      publicationsTitle: "发表论文",
      scholarLabel: "Google Scholar",
      educationTitle: "教育背景",
      education: [
        {
          school: "华东师范大学",
          degree: "药学博士（在读）",
          period: "2023 – 2027",
          note: "中国科协青年科技人才培育工程博士生专项计划（2026）"
        },
        {
          school: "华东理工大学",
          degree: "生物与医药硕士",
          period: "2020 – 2023",
          note: ""
        }
      ],
      industryTitle: "实习经历",
      industry: [
        {
          company: "创新工场 & SyneronTech",
          role: "算法实习生",
          period: "2022.10 – 2023.02",
          location: "北京",
          description:
            "基于 NCBI 构建大规模 mRNA CDS 语料库，主研密码子预训练模型 CodonESM（Zero/Few-shot 与微调），并开发部署蛋白表达量预测模型。"
        },
        {
          company: "巴斯夫（BASF）",
          role: "显微与分析实习生",
          period: "2021.05 – 2021.11",
          location: "上海",
          description:
            "负责高分子与催化材料微观形貌及表界面表征（AFM、SEM、激光共聚焦、BET 与表面张力分析）。"
        }
      ]
    },
    blog: {
      eyebrow: "博客",
      title: "技术解析、研究笔记与译稿",
      archivePageTitle: (page: number) => `博客归档 · 第 ${page} 页`,
      firstPage: "返回首页",
      postsCount: (n: number) => `${n} 篇文章`,
      categoriesCount: (n: number) => `${n} 个分类`,
      updatedPrefix: "更新于",
      allPosts: "全部文章",
      pageOf: (page: number, total: number) => `第 ${page} / ${total} 页`,
      archive: "归档",
      categories: "分类",
      tags: "标签",
      sources: "来源",
      years: "年份",
      searchPlaceholder: "搜索文章（支持中文 / 英文）…",
      searchAria: "搜索博客文章",
      clearSearch: "清除搜索",
      searching: "搜索中…",
      noResults: "未找到匹配文章。",
      searchUnavailable:
        "搜索索引暂不可用（本地开发请先运行 npm run build 生成 Pagefind 索引）。",
      newer: "上一页",
      older: "下一页",
      archiveEyebrow: "博客归档",
      archiveHeading: "按年份与月份整理的全部长文。",
      archiveDesc: "便于按时间线回溯技术解析、中文译稿与科研工程记录。",
      backToBlog: "返回博客",
      categoryEyebrow: "分类",
      tagEyebrow: "标签",
      tagDesc: (n: number) => `共收录 ${n} 篇相关文章。`,
      sourceEyebrow: "来源",
      sourceCountSuffix: (n: number) => `共 ${n} 篇文章。`
    },
    projects: {
      eyebrow: "项目",
      title: "项目作品",
      desc: "科研之外独立设计与开发的软件工具与系统，持续打磨更新。",
      filters: {
        all: "全部",
        research: "科研项目",
        software: "软件应用"
      },
      researchTitle: "科研项目与模型",
      researchSubtitle: "面向生物化学与蛋白质设计的研究工作、开源代码及算法流程。",
      softwareTitle: "软件与工具应用",
      softwareSubtitle: "面向日常科研与工程实践开发的应用、平台与效率工具。",
      statusLabels: {
        active: "维护中",
        live: "在线运行",
        published: "已发表",
        "open-source": "已开源",
        internal: "内部部署",
        "in-progress": "进行中"
      } as Record<string, string>,
      visitLabel: "访问站点",
      emptyAll: "科研项目与软件应用清单正在整理中，后续会陆续补充发布。",
      emptyResearch: "科研项目列表正在整理中。",
      emptySoftware: "软件应用列表正在整理中。"
    },
    notes: {
      eyebrow: "笔记",
      title: "研究笔记",
      desc: "记录数学推导、论文要点与科研软件工作流的简短笔记。"
    },
    readings: {
      eyebrow: "阅读",
      title: "论文阅读索引",
      empty: "精选论文与结构化阅读记录将持续整理于此。"
    },
    archive: {
      eyebrow: "归档",
      title: "按时间归档",
      desc: "按发布月份整理的全部文章、笔记与项目记录。"
    },
    notFound: {
      title: "页面未找到",
      desc: "你访问的页面不存在或已移动，可以返回首页或浏览最新文章。"
    },
    article: {
      copyLink: "复制链接",
      copied: "已复制",
      updated: "更新于",
      noteLabel: "说明",
      newer: "上一篇",
      older: "下一篇",
      allPrefix: "全部",
      top: "顶部",
      backToTop: "回到顶部",
      onThisPage: "目录",
      originalPrefix: "原文：",
      originalShort: "原文链接",
      protectedTitle: "加密文章",
      protectedDesc: "请输入访问密码，文章将在当前浏览器本地解密显示。",
      passwordLabel: "访问密码",
      passwordPlaceholder: "输入密码",
      showPassword: "显示密码",
      hidePassword: "隐藏密码",
      unlock: "解锁",
      unlocking: "解密中…",
      lock: "重新锁定",
      unlockedBanner: "已在当前标签页本地解密。",
      wrongPassword: "密码不正确，请重试。",
      preparing: "正在准备文章…"
    }
  }
} as const;
