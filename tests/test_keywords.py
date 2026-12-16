from keywords import cluster_keywords, describe, terms_of


def test_phrases_only_from_neighbouring_words():
    terms = terms_of("SAML SSO failing for our primary tenant. Employees cannot log in.")
    assert "saml sso" in terms and "primary tenant" in terms
    assert "failing primary" not in terms and "tenant employees" not in terms


def test_keywords_set_clusters_apart():
    kw = cluster_keywords({
        0: ["Webhook timeouts dropping events in eu-west", "Getting webhook timeouts constantly",
            "webhook timeout again on v0.14"],
        1: ["Login broken after SSO change", "cannot login with SSO", "SSO login fails with 500"],
    })
    assert kw[0][0] == "webhook timeouts"
    assert "timeout" not in kw[0]          # merged with "webhook timeouts"
    assert "sso" in " ".join(kw[1]) and "login" in " ".join(kw[1])


def test_describe():
    assert describe([]) == ""
    assert describe(["a"]) == "Tickets about a"
    assert describe(["a", "b", "c"]) == "Tickets about a, b and c"
