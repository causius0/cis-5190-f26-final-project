"""The rules of data_prep/links.py as runnable examples.

    python3 -m unittest data_prep/test_links.py
"""
import unittest

from data_prep import links


class NormalizeTest(unittest.TestCase):
    def test_tracking_parameters_and_trailing_slash_are_removed(self):
        url = "https://www.foxnews.com/politics/some-slug/?utm_source=rss"
        self.assertEqual(links.normalize(url), "https://www.foxnews.com/politics/some-slug")

    def test_missing_www_is_added(self):
        self.assertEqual(links.normalize("http://foxnews.com/us/some-slug"),
                         "https://www.foxnews.com/us/some-slug")

    def test_only_the_two_article_hosts_count(self):
        # Sitemaps also list images, and "nbc" is a substring of cnbc and nbcsports.
        for url in ("https://a57.foxnews.com/static.foxnews.com/foxnews.com/content/uploads/2026/02/1200/675/photo.jpg",
                    "https://www.cnbc.com/2023/05/05/synthetic-cnbc-story.html",
                    "https://www.nbcsports.com/nfl/news/some-slug",
                    "https://www.foxnews.com/"):
            self.assertIsNone(links.normalize(url), url)

    def test_label_comes_from_the_host(self):
        self.assertEqual(links.label_for("https://www.nbcnews.com/politics/some-slug-rcna1"), "NBC")
        self.assertEqual(links.label_for("https://www.foxnews.com/politics/some-slug"), "FoxNews")


class HeadlineTest(unittest.TestCase):
    def test_article_ids_counts_and_dates_disappear(self):
        url = "https://www.nbcnews.com/politics/congress/congresswoman-wrote-abortion-rights-bill-rcna36255"
        self.assertEqual(links.headline(url), "congresswoman wrote abortion rights bill")

    def test_underscores_split_like_hyphens_and_extensions_are_dropped(self):
        self.assertEqual(links.headline("https://www.foxnews.com/us/some_headline-2-words.html"),
                         "some headline words")

    def test_an_id_only_slug_has_no_headline(self):
        self.assertEqual(links.headline("https://www.nbcnews.com/id/wbna38022188"), "")
        self.assertEqual(links.headline("https://www.nbcnews.com/video/207575621738"), "")

    def test_percent_encoding_is_decoded(self):
        self.assertEqual(links.headline("https://www.foxnews.com/food-drink/caf%C3%A9-au-lait"),
                         "café au lait")

    def test_words_with_letters_and_digits_are_dropped_too(self):
        self.assertEqual(links.headline("https://www.nbcnews.com/news/world/jennifer-lopez-sorry-flna6C10497316"),
                         "jennifer lopez sorry")

    def test_a_period_inside_a_word_is_kept(self):
        # The submitted preprocess.py used to cut this to "u.s".
        self.assertEqual(links.headline("https://www.nbcnews.com/video/u.s.-and-china-strike-historic-climate-change-deal-357128259564"),
                         "u.s. and china strike historic climate change deal")


class SectionAndYearTest(unittest.TestCase):
    def test_section_is_the_first_path_segment(self):
        self.assertEqual(links.section("https://www.nbcnews.com/now/video/some-slug-123"), "now")
        self.assertEqual(links.section("https://www.foxnews.com/live-news/some-slug"), "live-news")

    def test_nbc_uses_the_sitemap_month_everything_else_lastmod(self):
        self.assertEqual(links.year_of("https://www.nbcnews.com/sitemap/nbcnews/sitemap-2024-10-article.xml", "2026-11-05"), 2024)
        self.assertEqual(links.year_of("https://www.nbcnews.com/sitemap/nbcnews/sitemap-select.xml", "2025-03-01"), 2025)
        self.assertEqual(links.year_of("", "2023-07-30T12:00:00Z"), 2023)
        self.assertIsNone(links.year_of("", ""))


if __name__ == "__main__":
    unittest.main()
