(() => {
  const root = document.documentElement;
  const toggle = document.querySelector(".language-toggle");
  const description = document.querySelector('meta[name="description"]');
  const ogTitle = document.querySelector('meta[property="og:title"]');
  const ogDescription = document.querySelector('meta[property="og:description"]');
  const ogLocale = document.querySelector('meta[property="og:locale"]');

  const defaultCopy = {
    zh: {
      title: "刘盎希",
      description:
        "刘盎希，西安交通大学人工智能专业本科生、人工智能与机器人研究所（IAIR）2027 级拟录取学术型硕士，关注多智能体决策、具身智能、博弈论与计算机视觉。",
      ogDescription:
        "西安交通大学人工智能专业本科生，拟赴人机所（IAIR）张雪涛教授课题组攻读学术型硕士。",
      locale: "zh_CN",
      label: "Switch to English",
    },
    en: {
      title: "Angxi Liu",
      description:
        "Angxi Liu is an AI undergraduate and incoming academic M.S. student at the Institute of Artificial Intelligence and Robotics (IAIR), Xi’an Jiaotong University, focusing on multi-agent decision-making, embodied intelligence, game theory, and computer vision.",
      ogDescription:
        "AI Undergraduate & Incoming Academic M.S. Student at IAIR, Xi’an Jiaotong University.",
      locale: "en_US",
      label: "切换到中文",
    },
  };

  const copy = {
    zh: {
      ...defaultCopy.zh,
      title: root.dataset.titleZh || defaultCopy.zh.title,
      description: root.dataset.descriptionZh || defaultCopy.zh.description,
      ogDescription: root.dataset.descriptionZh || defaultCopy.zh.ogDescription,
    },
    en: {
      ...defaultCopy.en,
      title: root.dataset.titleEn || defaultCopy.en.title,
      description: root.dataset.descriptionEn || defaultCopy.en.description,
      ogDescription: root.dataset.descriptionEn || defaultCopy.en.ogDescription,
    },
  };

  function setLanguage(language, persist = true) {
    const next = language === "en" ? "en" : "zh";
    root.dataset.language = next;
    root.lang = next === "zh" ? "zh-CN" : "en";

    if (toggle) {
      toggle.setAttribute("aria-label", copy[next].label);
      toggle.title = copy[next].label;
    }

    document.title = copy[next].title;
    if (description) description.content = copy[next].description;
    if (ogTitle) ogTitle.content = copy[next].title;
    if (ogDescription) ogDescription.content = copy[next].ogDescription;
    if (ogLocale) ogLocale.content = copy[next].locale;
    if (persist) {
      try {
        localStorage.setItem("angxi-language-v2", next);
      } catch (_) {
        // The switch still works when browser storage is unavailable.
      }
    }
  }

  setLanguage(root.dataset.language, false);

  toggle?.addEventListener("click", () => {
    setLanguage(root.dataset.language === "zh" ? "en" : "zh");
  });

  const year = document.getElementById("current-year");
  if (year) year.textContent = new Date().getFullYear();
})();
