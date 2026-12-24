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
      "/blog": "Blog",
      "/notes": "Notes",
      "/readings": "Readings",
      "/about": "About"
    } as Record<string, string>,
    footer: {
      about: "About",
      blog: "Blog",
      notes: "Notes",
      readings: "Readings",
      archive: "Archive",
      rss: "RSS",
      contact: "Contact"
    },
    home: {
      intro:
        "Ph.D. candidate in pharmacy working on AI for science and protein engineering. Writing notes on generative models and scientific AI.",
      aboutLink: "About",
      selectedEyebrow: "Selected",
      selectedTitle: "Latest writing & notes",
      archive: "Archive",
      recentLog: "Recent log",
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
      eyebrow: "About",
      path: "ECUST → ECNU",
      location: "Shanghai, China",
      credential: "2026 CAST Doctoral Fellow",
      role: "Ph.D. Candidate in Pharmacy · AI for Science",
      toc: {
        overview: "Overview",
        highlights: "Highlights",
        publications: "Publications",
        background: "Background"
      },
      bioIntroPrefix: "I am a Ph.D. candidate in Pharmacy at ",
      bioSchool1: "East China Normal University",
      bioIntroMid: " and a recipient of the ",
      bioHonor:
        "2026 CAST Young Science and Technology Talent Cultivation Program (Doctoral Student Track)",
      bioIntroMid2: ". Previously, I earned my M.S. in Biology and Medicine at ",
      bioSchool2: "East China University of Science and Technology",
      bioIntroSuffix: ".",
      bioSecond:
        "My research sits at the intersection of AI and protein science, focusing on end-to-end computational methods validated alongside wet-lab experiments:",
      researchPillars: [
        {
          title: "Protein & Enzyme Engineering",
          description:
            "Wet-lab-in-the-loop computational optimization and discovery for genome editors and catalytic enzymes."
        },
        {
          title: "De Novo Protein Design",
          description:
            "Structure- and conformation-guided de novo design of functional protein binders and VHH nanobodies."
        },
        {
          title: "Autonomous Research Agents",
          description:
            "Agentic workflows coordinating multi-strategy generation, evaluation, and iterative refinement for protein engineering."
        },
        {
          title: "Protein Foundation Models",
          description:
            "Multimodal protein LLM post-training (SFT / DPO), inverse folding, and zero-shot fitness prediction."
        }
      ],
      contactPrompt:
        "Always happy to discuss protein design, scientific agents, or potential collaborations — feel free to reach out by email.",
      highlightsTitle: "Highlights",
      highlights: [
        {
          year: "2026",
          text: "Selected for the 2026 CAST Young Science and Technology Talent Cultivation Program (Doctoral Student Track)."
        },
        {
          year: "2026",
          text: "Published first-author reviews in Acta Pharmaceutica Sinica B and Advanced Cancer Research, and co-authored a Transformer-based LNP model in Briefings in Bioinformatics."
        },
        {
          year: "2025",
          text: "Co-authored a methodology review on drug target identification and discovery in Scientia Sinica Chimica."
        },
        {
          year: "2024",
          text: "Co-authored EvoLlama on arXiv, combining protein structure and sequence representations for multimodal LLMs."
        }
      ],
      publicationsTitle: "Selected Publications",
      publicationsNote: "Full list on",
      backgroundTitle: "Education & Industry",
      educationLabel: "Education",
      education: [
        {
          degree: "Ph.D. Candidate in Pharmacy",
          school: "East China Normal University",
          period: "2023 – 2027",
          note: "2026 CAST Young Science and Technology Talent Cultivation Program (Doctoral Track)"
        },
        {
          degree: "M.S. in Biology and Medicine",
          school: "East China University of Science and Technology",
          period: "2020 – 2023",
          note: ""
        }
      ],
      industryLabel: "Industry",
      industry: [
        {
          role: "Algorithm Intern",
          company: "Sinovation Ventures & SyneronTech",
          period: "2022.10 – 2023.02",
          location: "Beijing",
          description:
            "Built a large-scale NCBI mRNA CDS corpus, led codon language model CodonESM research (zero/few-shot & fine-tuning), and deployed deep-learning protein expression models."
        },
        {
          role: "Microscopy & Materials Analysis Intern",
          company: "BASF",
          period: "2021.05 – 2021.11",
          location: "Shanghai",
          description:
            "Characterized polymer and catalytic material morphology and interfacial properties (AFM, SEM, confocal microscopy, BET, surface tension)."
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
      "/blog": "博客",
      "/notes": "笔记",
      "/readings": "阅读",
      "/about": "关于"
    } as Record<string, string>,
    footer: {
      about: "关于",
      blog: "博客",
      notes: "笔记",
      readings: "阅读",
      archive: "归档",
      rss: "RSS",
      contact: "联系"
    },
    home: {
      intro:
        "药学博士在读，聚焦 AI for Science 与蛋白质工程，记录生成模型与科学智能笔记。",
      aboutLink: "关于",
      selectedEyebrow: "精选",
      selectedTitle: "最新文章与笔记",
      archive: "归档",
      recentLog: "近期记录",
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
      eyebrow: "关于",
      path: "ECUST → ECNU",
      location: "中国 · 上海",
      credential: "2026 中国科协青托博士生专项",
      role: "药学博士在读 · AI for Science",
      toc: {
        overview: "简介与方向",
        highlights: "近期进展",
        publications: "发表论文",
        background: "教育与实习"
      },
      bioIntroPrefix: "现为",
      bioSchool1: "华东师范大学",
      bioIntroMid: "药学博士研究生，入选",
      bioHonor: " 2026 年中国科协青年科技人才培育工程博士生专项计划",
      bioIntroMid2: "；此前于",
      bioSchool2: "华东理工大学",
      bioIntroSuffix: "获生物与医药硕士学位。",
      bioSecond:
        "研究聚焦于人工智能与蛋白质科学的交叉方向，围绕干湿实验闭环开展计算方法与系统构建：",
      researchPillars: [
        {
          title: "蛋白与酶工程",
          description:
            "面向基因编辑酶与催化酶开展干湿实验闭环的计算优化、挖掘与理性改造。"
        },
        {
          title: "蛋白从头设计",
          description:
            "围绕目标结构与构象开展功能蛋白 Binder 与 VHH 纳米抗体的从头设计。"
        },
        {
          title: "自主科研智能体",
          description:
            "构建面向蛋白质设计全流程的自主智能体系统，统一调度多策略生成、评估与闭环迭代。"
        },
        {
          title: "蛋白基础与多模态模型",
          description:
            "探索多模态蛋白大模型后训练（SFT / DPO）、逆折叠建模与零样本适应度预测。"
        }
      ],
      contactPrompt:
        "长期关注蛋白质设计、生成模型与科研智能体，欢迎邮件交流或科研合作。",
      highlightsTitle: "近期进展",
      highlights: [
        {
          year: "2026",
          text: "入选 2026 年中国科协青年科技人才培育工程博士生专项计划。"
        },
        {
          year: "2026",
          text: "以第一作者在 Acta Pharmaceutica Sinica B 与 Advanced Cancer Research 发表 AI 药物发现综述，并合作于 Briefings in Bioinformatics 发表 LNP 转染效率预测模型。"
        },
        {
          year: "2025",
          text: "合作综述发表于《中国科学：化学》（Scientia Sinica Chimica），系统总结药物靶点识别与发现方法。"
        },
        {
          year: "2024",
          text: "参与发布多模态蛋白大模型 EvoLlama（arXiv），融合结构与序列表示提升大模型对蛋白质的理解能力。"
        }
      ],
      publicationsTitle: "发表论文",
      publicationsNote: "完整列表见",
      backgroundTitle: "教育与实习",
      educationLabel: "教育背景",
      education: [
        {
          degree: "药学博士（在读）",
          school: "华东师范大学",
          period: "2023 – 2027",
          note: "入选 2026 年中国科协青年科技人才培育工程博士生专项计划"
        },
        {
          degree: "生物与医药硕士",
          school: "华东理工大学",
          period: "2020 – 2023",
          note: ""
        }
      ],
      industryLabel: "实习经历",
      industry: [
        {
          role: "算法实习生",
          company: "创新工场 & SyneronTech",
          period: "2022.10 – 2023.02",
          location: "北京",
          description:
            "基于 NCBI 构建大规模 mRNA CDS 语料库，主研密码子预训练模型 CodonESM（Zero/Few-shot 与微调），并部署蛋白表达量预测模型。"
        },
        {
          role: "显微与分析实习生",
          company: "巴斯夫新材料有限公司（BASF）",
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
