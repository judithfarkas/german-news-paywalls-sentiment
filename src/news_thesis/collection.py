"""Offline parsers refactored from the four final collection notebooks.

The selectors describe publisher HTML observed during the 2023 collection;
they are not verified against current websites. Pass saved, legitimately
obtained HTML to these functions. Browser logins, consent interactions, and
network orchestration are intentionally outside this module.
"""

from datetime import date, datetime
import re
from urllib.parse import urljoin, urlparse


BASE_URLS = {
    "Bild": "https://www.bild.de",
    "SZ": "https://www.sueddeutsche.de",
    "Spiegel": "https://www.spiegel.de",
    "Welt": "https://www.welt.de",
}


def _check_outlet(outlet):
    if outlet not in BASE_URLS:
        raise ValueError("Outlet must be Bild, SZ, Spiegel, or Welt.")


def _soup(html):
    try:
        from bs4 import BeautifulSoup
    except ImportError as error:
        raise ImportError("Install beautifulsoup4 to parse saved publisher HTML.") from error
    return BeautifulSoup(html, "html.parser")


def _text(element):
    return element.get_text(" ", strip=True) if element is not None else None


def _headline(kicker, headline):
    parts = [part for part in [_text(kicker), _text(headline)] if part]
    return ": ".join(parts) or None


def _link(element, outlet):
    if element is None or not element.get("href"):
        return None
    url = urljoin(BASE_URLS[outlet], element["href"])
    parsed = urlparse(url)
    expected = urlparse(BASE_URLS[outlet]).hostname.removeprefix("www.")
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {expected, "www." + expected}:
        return None
    return url


def _time(text):
    match = re.search(r"\b(\d{1,2})[.:](\d{2})(?:\s*Uhr)?", text or "")
    if not match:
        return None
    hour, minute = map(int, match.groups())
    if hour > 23 or minute > 59:
        return None
    return "{:02d}:{:02d}".format(hour, minute)


def archive_url(outlet, day, section=None, page=1):
    """Construct a historical daily URL, or an SZ monthly section page URL."""
    _check_outlet(outlet)
    if not isinstance(day, date):
        raise TypeError("day must be a datetime.date.")
    if outlet == "Bild":
        return BASE_URLS[outlet] + "/themen/uebersicht/archiv/archiv-82532020.bild.html?archiveDate=" + day.isoformat()
    if outlet == "Spiegel":
        return BASE_URLS[outlet] + "/nachrichtenarchiv/artikel-" + day.strftime("%d.%m.%Y") + ".html"
    if outlet == "Welt":
        return BASE_URLS[outlet] + "/schlagzeilen/nachrichten-vom-{}-{}-{}.html".format(day.day, day.month, day.year)
    if section not in {"politik", "wirtschaft", "panorama"} or not isinstance(page, int) or page < 1:
        raise ValueError("SZ requires a section (politik/wirtschaft/panorama) and positive page number.")
    return BASE_URLS[outlet] + "/archiv/{}/{}/{:02d}/page/{}".format(section, day.year, day.month, page)


def parse_archive(html, outlet, day, section=None):
    """Extract candidate records using historical section/media exclusions.

    An empty result can indicate either an empty archive or changed markup.
    SZ archives are monthly: publication dates remain missing until the
    article page is parsed; the supplied context date is never invented as
    an article's publication date.
    """
    _check_outlet(outlet)
    archive_url(outlet, day, section=section)  # Validate the context.
    soup = _soup(html)
    selector = {"Bild": "article.stage-feed-item", "SZ": "div.entrylist__entry",
                "Spiegel": "article[aria-label]", "Welt": "article.c-teaser--archive"}[outlet]
    rows = []
    seen = set()
    for article in soup.select(selector):
        row = {"News Website": outlet, "Date": day.strftime("%d.%m.%Y"), "Time": None}
        if outlet == "Bild":
            category = _text(article.select_one(".stage-feed-item__channel"))
            if category not in {"Politik", "Inland", "Ausland", "Ausland und Internationales",
                                "Wirtschaft", "Politik und Wirtschaft", "News"} or article.select_one("svg.stage-feed-item__video"):
                continue
            row.update(Section=category, Headline=_headline(article.select_one(".stage-feed-item__kicker"),
                                                           article.select_one(".stage-feed-item__headline")))
            link = _link(article.select_one("a.stage-feed-item__link"), outlet)
            row["Time"] = _time(_text(article.select_one(".stage-feed-item__marks time")))
            plus = article.select_one("svg.stage-feed-item__plus") is not None
            if link and "kreditvergleich" in link:
                continue
        elif outlet == "SZ":
            if "Video" in (_text(article.select_one(".entrylist__icon")) or "") or "Videokolumne" in (_text(article.select_one(".entrylist__overline")) or ""):
                continue
            link = _link(article.select_one("a.entrylist__link"), outlet)
            if link and "/projekte" in urlparse(link).path:
                continue
            row.update(Section=section.capitalize(), Date=None,
                       Headline=_headline(article.select_one(".entrylist__overline"), article.select_one(".entrylist__title")),
                       Source=_text(article.select_one(".breadcrumb-list__item")))
            plus = article.select_one("img.entrylist__payicon") is not None
        elif outlet == "Spiegel":
            category = next((_text(e) for e in article.select("span") if _text(e) in {"Wirtschaft", "Politik", "Panorama"}), None)
            markup = str(article)
            excluded = ["spon-video", "spon-gallery", "spon-audio", 'data-icon-auxiliary="Audio"']
            if category is None or any(flag in markup for flag in excluded):
                continue
            anchor = article.find("a")
            link = _link(anchor, outlet)
            headline = anchor.get("title") if anchor else None
            row.update(Section=category, Headline=headline or _text(anchor))
            publication = next((_text(e) for e in article.select("span") if "Uhr" in (_text(e) or "")), None)
            row["Time"] = _time(publication)
            plus = "spon-spplus-flag-m" in markup
            if "kolumne" in ((link or "") + (row["Headline"] or "")).lower():
                continue
        else:
            category = article.select_one("a.c-teaser__badge-link[title]")
            if category is None or category.get("title") not in {"politik", "wirtschaft", "vermischtes"}:
                continue
            if article.find_parent("div", attrs={"aria-labelledby": ["tab-videos", "tab-gallery"]}):
                continue
            anchor = article.select_one("a.c-teaser__headline-link")
            link = _link(anchor, outlet)
            row.update(Section=category["title"].capitalize(),
                       Headline=anchor.get("aria-label") or _text(anchor) if anchor else None)
            row["Time"] = _time(_text(article.select_one(".c-teaser__date")))
            plus = article.find("title", string="Weltplus Artikel") is not None
        if link is None or link in seen:
            continue
        row.update({"Link": link, "Archive Plus": int(plus)})
        rows.append(row)
        seen.add(link)
    return rows


def parse_article(html, outlet):
    """Extract article metadata from a saved historical HTML snapshot.

    Missing body containers yield missing counts, not zero. This function
    cannot determine whether a saved page contains the complete article.
    """
    _check_outlet(outlet)
    soup = _soup(html)
    selectors = {
        "Bild": (".conversion-text p, .article-body p", ".article-body", "span.author__name",
                 "aside.related-topics, div.fig__caption__meta"),
        "Spiegel": ("div.RichText", 'div[data-area="body"]', "div.font-sansUI.mt-8",
                    '[data-area="related_articles"], [data-area="affiliatebox"], [data-area="contentbox"], [data-area="image"], [data-area="audio"], .subscribe, [data-component="CustomConsent"]'),
        "Welt": (".c-summary__intro, .c-summary__headline", "div.c-article-text.c-content-container", "div.c-source",
                 ".c-inline-element, .c-inline-teaser, .c-image-element"),
        "SZ": ("p.css-1485smx, div.apos-rich-text p", 'div[itemprop="articleBody"]', None,
               "figure.teaserable-layout--teaser"),
    }
    abstract_selector, body_selector, source_selector, remove_selector = selectors[outlet]
    abstract = _text(soup.select_one(abstract_selector))
    if outlet == "SZ" and soup.select_one("div.css-idx9dq ul") is not None:
        bullet_text = _text(soup.select_one("div.css-idx9dq ul"))
        abstract = " ".join(part for part in [abstract, bullet_text] if part) or None
    body = soup.select_one(body_selector)
    if body is not None:
        for excluded in body.select(remove_selector):
            excluded.decompose()
    body_text = _text(body)
    result = {"Abstract": abstract, "Body Words": len(body_text.split()) if body_text is not None else None,
              "Body Characters": len(body_text) if body_text is not None else None}
    if source_selector:
        result["Source"] = _text(soup.select_one(source_selector))
    if outlet == "Bild":
        result["News Plus"] = int(soup.select_one("p.premium-mark") is not None) if body is not None else None
        keywords = soup.select_one('meta[name="keywords"]')
        result["Theme Tags"] = [v.strip() for v in keywords.get("content", "").split(",") if v.strip()] if keywords else None
    elif outlet == "Spiegel":
        header = soup.select_one('header[data-area="intro"]')
        result["News Plus"] = int(header.select_one("svg#spon-spplus-flag-l") is not None) if header else None
        result["Theme Tags"] = [_text(e) for e in soup.select(".polygon-swiper-wrapper a span")] or None
    elif outlet == "Welt":
        header = soup.select_one("div.o-dreifaltigkeit.c-container--mobile-padding")
        result["News Plus"] = int(header.select_one("span.c-premium-icon") is not None) if header else None
        result["Theme Tags"] = [_text(e) for e in soup.select("a.c-inline-navigation__link")] or None
    else:
        result["Theme Tags"] = [_text(e) for e in soup.select("ul.css-vwv0sz a")] or None
        time = soup.find("time")
        if time and time.get("datetime"):
            published = datetime.fromisoformat(time["datetime"].replace("Z", "+00:00"))
            result.update(Date=published.strftime("%d.%m.%Y"), Time=published.strftime("%H:%M"))
    return result
