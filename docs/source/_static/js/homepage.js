"use strict";

/**
 * Copy text to clipboard (handles both code snippets and install commands).
 */
function homepageCopyToClipboard(btn) {
    var targetId = btn.getAttribute("data-copy-target");
    var el = targetId ? document.getElementById(targetId) : null;
    var text = el ? el.innerText : btn.parentElement.getAttribute("data-copy");

    if (!text) return;

    var showSuccess = function () {
        var icon = btn.querySelector("i");
        if (icon) icon.className = "fa-solid fa-check";
        btn.classList.add("is-copy-success");
        setTimeout(function () {
            if (icon) icon.className = "fa-regular fa-copy";
            btn.classList.remove("is-copy-success");
        }, 2000);
    };

    var fallbackCopy = function () {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); } catch (e) {}
        document.body.removeChild(ta);
        showSuccess();
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(showSuccess).catch(fallbackCopy);
    } else {
        fallbackCopy();
    }
}

/**
 * Call onChange(true|false) whenever el enters or leaves the view, or the tab
 * is shown or hidden. Fires only when the combined state changes.
 */
function homepageWatchActive(el, onChange) {
    var inView = false;
    var active = false;

    function update() {
        var next = inView && !document.hidden;
        if (next === active) return;
        active = next;
        onChange(active);
    }

    new IntersectionObserver(function(entries) {
        inView = entries[entries.length - 1].isIntersecting;
        update();
    }, { threshold: 0.25 }).observe(el);
    document.addEventListener("visibilitychange", update);
}

function homepagePlay(video) {
    var playPromise = video.play();
    if (playPromise) { playPromise.catch(function() {}); }
}

/**
 * Load a demo in stages while it is in view: the poster is already shown, then
 * data-src (compressed video) is loaded and played, then, once that has
 * buffered, data-src-hq (full video) is loaded and swapped in at the same time.
 */
function homepageStageVideo(video) {
    var hqUrl = video.getAttribute("data-src-hq");
    var current = video;
    var next = null;
    var nextReady = false;
    var compressedReady = false;
    var active = false;

    function dropNext() {
        if (!next) return;
        next.removeAttribute("src");
        next.load();
        next = null;
        nextReady = false;
    }

    function swapIn() {
        var incoming = next;
        var outgoing = current;
        incoming.addEventListener("seeked", function() {
            if (next !== incoming) return;
            outgoing.replaceWith(incoming);
            outgoing.pause();
            outgoing.removeAttribute("src");
            outgoing.load();
            current = incoming;
            next = null;
            nextReady = false;
            if (active) homepagePlay(current);
        }, { once: true });
        incoming.currentTime = outgoing.currentTime;
    }

    function loadNext() {
        var incoming;
        if (next || !compressedReady || !hqUrl) return;
        incoming = current.cloneNode(false);
        incoming.muted = true;
        incoming.preload = "auto";
        incoming.addEventListener("canplaythrough", function() {
            if (next !== incoming) return;
            nextReady = true;
            if (active) swapIn();
        }, { once: true });
        incoming.addEventListener("error", function() {
            if (next !== incoming) return;
            next = null;
            hqUrl = null;
        }, { once: true });
        next = incoming;
        incoming.src = hqUrl;
    }

    video.addEventListener("canplaythrough", function() {
        compressedReady = true;
        if (active) loadNext();
    }, { once: true });

    homepageWatchActive(video.parentElement, function(isActive) {
        active = isActive;
        if (!active) {
            current.pause();
            if (!nextReady) dropNext();
            return;
        }
        if (!current.getAttribute("src")) current.src = video.getAttribute("data-src");
        homepagePlay(current);
        if (nextReady) swapIn();
        else loadNext();
    });
}

/**
 * Play every demo video only while it is in view; staged ones also load lazily.
 */
document.addEventListener("DOMContentLoaded", function() {
    document.querySelectorAll("video").forEach(function(video) {
        if (video.hasAttribute("data-src-hq")) {
            homepageStageVideo(video);
            return;
        }
        homepageWatchActive(video, function(active) {
            if (active) homepagePlay(video);
            else video.pause();
        });
    });
});

/**
 * Handle tabs for the "Across the sciences" section.
 */
document.addEventListener("DOMContentLoaded", function() {
    var tabs = document.querySelectorAll(".fury-sciences__tab");
    var displayImg = document.getElementById("fury-sciences-img");
    var displayTitle = document.getElementById("fury-sciences-title");
    var displayDesc = document.getElementById("fury-sciences-desc");

    if (!tabs.length || !displayImg) return;

    var contentData = {
        "engineering": {
            title: "Engineering",
            desc: "Robot-arm kinematics, assemblies and simulation output, animated as scene graphs."
        },
        "physics": {
            title: "Physics",
            desc: "Simulate particle collisions, wave propagation, and complex physical phenomena."
        },
        "chemistry": {
            title: "Chemistry",
            desc: "Visualize molecular structures, protein folding, and chemical reactions."
        },
        "astronomy": {
            title: "Astronomy",
            desc: "Render galaxies, orbital mechanics, and volumetric stellar data."
        },
        "aerospace": {
            title: "Aerospace",
            desc: "Visualize flow dynamics, wind tunnel simulations, and orbital trajectories."
        },
        "biology": {
            title: "Biology",
            desc: "Explore cellular structures, tissue imaging, and medical scans in 3D."
        },
        "data-science": {
            title: "Data science",
            desc: "Plot massive multi-dimensional datasets with GPU-accelerated rendering."
        },
        "network-science": {
            title: "Network science",
            desc: "Navigate complex interconnected graphs with millions of nodes and edges."
        },
        "mathematics": {
            title: "Mathematics",
            desc: "Render complex functions, manifolds, and topological structures."
        }
    };

    var currentIndex = 0;
    var intervalId = null;
    var delay = 2500; // 2.5 seconds delay
    var carouselContainer = document.querySelector(".fury-sciences__tabs");
    var userInteracted = false;

    // --- Preload the small per-tab posters, once in view ---
    var currentSrc = displayImg.getAttribute("src");
    var basePath = "";
    var warmed = false;
    if (currentSrc) {
        var parts = currentSrc.split("popup/");
        if (parts.length === 2) basePath = parts[0] + "popup/";
    }

    function warmCache() {
        if (warmed || !basePath) return;
        warmed = true;
        Object.keys(contentData).forEach(function(key) {
            new Image().src = basePath + key + ".jpg";
        });
    }

    function startCarousel() {
        if (intervalId) return;

        intervalId = setInterval(function() {
            currentIndex = (currentIndex + 1) % tabs.length;
            activateTab(tabs[currentIndex]);
        }, delay);
    }

    function stopCarousel() {
        if (intervalId) {
            clearInterval(intervalId);
            intervalId = null;
        }
    }

    function activateTab(tab) {
        tabs.forEach(function(t) {
            t.classList.remove("active");
            t.setAttribute("aria-selected", "false");
        });
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");

        var target = tab.getAttribute("data-target");
        var data = contentData[target];

        if (data) {
            displayTitle.innerText = data.title;
            displayDesc.innerText = data.desc;

            var nextSrc = null;
            if (basePath) {
                nextSrc = basePath + target + ".mp4";
            } else {
                // Fallback if structure was different
                var fallbackParts = displayImg.getAttribute("src").split("popup/");
                if (fallbackParts.length === 2) {
                    nextSrc = fallbackParts[0] + "popup/" + target + ".mp4";
                }
            }
            if (nextSrc) {
                displayImg.setAttribute("poster", nextSrc.replace(/\.mp4$/, ".jpg"));
                displayImg.setAttribute("src", nextSrc);
                // <video> needs an explicit reload + play after src change
                displayImg.load();
                var playPromise = displayImg.play();
                if (playPromise) { playPromise.catch(function() {}); }
            }
        }
    }

    tabs.forEach(function(tab, index) {
        tab.addEventListener("click", function() {
            currentIndex = index;
            activateTab(this);
            // stop auto-play permanently when user takes manual control
            userInteracted = true;
            stopCarousel();
        });
    });

    if (carouselContainer) {
        // Pause auto-play while hovered or focused
        var pauseCarousel = function() {
            if (!userInteracted) stopCarousel();
        };
        var resumeCarousel = function() {
            if (!userInteracted) startCarousel();
        };

        carouselContainer.addEventListener("mouseenter", pauseCarousel);
        carouselContainer.addEventListener("mouseleave", resumeCarousel);
        carouselContainer.addEventListener("focusin", pauseCarousel);
        carouselContainer.addEventListener("focusout", resumeCarousel);
    }

    homepageWatchActive(displayImg, function(active) {
        if (!active) {
            stopCarousel();
            return;
        }
        warmCache();
        if (!userInteracted) startCarousel();
    });
});

/**
 * Handle tabs for the installation commands section.
 */
document.addEventListener("DOMContentLoaded", function() {
    var terminalTabs = document.querySelectorAll(".fury-cta__tab");
    if (!terminalTabs.length) return;

    terminalTabs.forEach(function(tab) {
        tab.addEventListener("click", function() {
            var targetId = this.getAttribute("data-target");

            // Remove active class from all tabs and contents
            document.querySelectorAll(".fury-cta__tab").forEach(function(t) {
                t.classList.remove("active");
                t.setAttribute("aria-selected", "false");
            });
            document.querySelectorAll(".fury-cta__terminal").forEach(function(c) {
                c.classList.remove("active");
            });

            // Add active class to clicked tab and corresponding content
            this.classList.add("active");
            this.setAttribute("aria-selected", "true");
            var targetContent = document.getElementById(targetId);
            if (targetContent) {
                targetContent.classList.add("active");
            }
        });
    });
});
