# Review protocol (fixed before the search) -- scoping review reported per PRISMA-ScR
Date fixed: 2026-11-05.   Survey: "Image Enhancement for Infrared Sensors in MWIR and LWIR ... : A Survey" (revision)

## Review questions
RQ-L1  Which deep-learning method families (CNN, GAN, Transformer, diffusion, hybrid) have been proposed or evaluated
       for enhancement of thermal-infrared (MWIR/LWIR) imagery, for which tasks, and how has this changed since 2016?
RQ-L2  On what data (synthetic degradation vs real paired / unpaired sensor data; sensor band) are they trained and evaluated?
RQ-L3  How are they evaluated (full-reference vs no-reference metrics, task-based evaluation, scene-level separation,
       statistics) and how often are code / data released?

## Information sources
1. OpenAlex (api.openalex.org), field title_and_abstract, scripted (sr_harvest.py), full log in search_log.json
2. arXiv (export.arxiv.org API), field abstract, scripted (sr_harvest.py)
3. IEEE Xplore (Command Search, Abstract field)              -- run manually, CSV export, date of search recorded
4. Scopus (TITLE-ABS-KEY)                                     -- run manually, CSV export, date of search recorded
Window: 2016-01-01 to the search date.  Language: English.
Supplementary: references of the included surveys and of the original manuscript (backward citation check).

## Query: three blocks combined with AND (see sr_harvest.py for the exact strings)
A  thermal infrared imagery (infrared/thermal image(s)/imaging/imagery, thermal infrared, MWIR, LWIR, mid-/long-wave infrared)
B  task (denoising, noise removal/reduction, super-resolution, enhancement, restoration, (non)uniformity correction,
   destriping, stripe noise, fixed pattern noise, deblurring)
C  method (deep learning, neural network, convolutional, CNN, GAN, generative adversarial, transformer, diffusion)

## Eligibility
INCLUDE (all must hold)
 I1 primary study that proposes or experimentally evaluates a deep-learning method
 I2 input imagery is thermal infrared (MWIR 3-5 um and/or LWIR 8-14 um; "thermal camera" without band counts as thermal)
 I3 task is image restoration / enhancement of the IR image itself: denoising, FPN/stripe removal, non-uniformity correction,
    super-resolution, deblurring, contrast/detail enhancement, or combined restoration
 I4 journal article, conference paper, or arXiv preprint, English, 2016 - search date
EXCLUDE (any)
 E1 not deep learning (classical only)
 E2 not thermal IR: NIR, SWIR, visible, hyperspectral, IR spectroscopy (FTIR/Raman), astronomy, non-imaging
 E3 other task: IR-visible fusion, colorization / IR-to-visible translation, detection, segmentation, tracking,
    recognition, temperature estimation without image enhancement, small-target detection
 E4 not a primary study: survey/review (recorded separately as background), editorial, thesis, patent, dataset paper only
 E5 duplicate / superseded version (preprint and journal of the same work -> keep the journal version)
 E6 no abstract and title insufficient to decide -> resolved at full text

## Screening
 Stage 0  automatic de-duplication (DOI, then normalised title)
 Stage 1  title/abstract screening against I1-I4 / E1-E6, every decision recorded with the criterion code.
          Performed with AI assistance (Claude, Anthropic); a random 10% sample is screened independently by the first
          author, agreement (percent and Cohen's kappa) is reported, disagreements resolved by discussion.
 Stage 2  full text for: the studies discussed in detail in the survey and any record undecidable from the abstract.
## Data charting (from title/abstract; full text where needed)
 year, venue type, method family, task(s), IR band, sensor/dataset, training data (synthetic/real-paired/real-unpaired),
 metrics (full-reference / no-reference / task-based), evaluation split (scene-level?), code available
## Synthesis
 PRISMA-ScR flow diagram; counts by year x family and task; tables of data/metric practices; narrative synthesis.

## Amendment 1 (2026-11-05, after de-duplication, BEFORE any screening decision)
Because of the volume (3,714 unique records), a documented rule-based title triage precedes manual screening:
 - metadata exclusions: type in {dissertation, dataset, data-paper, editorial, paratext, erratum, retraction,
   supplementary-materials, report, book, other, conference-abstract} -> E4; language not English -> I4 fail;
   type "review" -> recorded as survey (background).
 - title regexes (see sr_screen.py): TASK = restoration/enhancement terms; EXCL = other-task / non-thermal terms.
   Title with EXCL and without TASK -> excluded (E3/E2) after validation: a random sample of 150 such titles is read
   manually and the false-exclusion rate is reported.  All other records are screened manually (title, then abstract).

## Verification of AI-assisted screening (2026-11-05)
Blinded 10% sample (372 records) screened independently by the first author.
Agreement 96.5%, Cohen's kappa 0.79 (n = 370 decidable; 2 records pending full text).
Disagreement resolution (by discussion):
 - Shallow / adaptive neural-network NUC (LMS / Scribner-type, FPGA ANN) is NOT deep learning -> E1 (first author agreed; records 2842, 2397 excluded).
 - Visible/RGB-GUIDED thermal SR / enhancement (output = enhanced thermal image, visible image only an auxiliary input)
   is INCLUDED and charted as a separate subgroup "RGB-guided" (first author agreed). IR-visible fusion, colorization
   and IR<->visible translation remain excluded (E3). The experimental benchmark of the survey covers single-image
   (thermal-only) methods only, because the evaluated camera has no co-registered visible channel.
 - Disagreement resolution (2026-11-05):
   * 1085 (PIFRNet), 137, 208, 2564 use no visible image -> INCLUDED (thermal-only restoration; reviewer slip; confirmed by first author).
   * Task-coupled studies (restoration + detection/classification/segmentation): INCLUDED when the
     restoration step is a proposed or explicitly measured component; EXCLUDED (E4) when restoration is only
     an off-the-shelf preprocessing step that is not evaluated. Applied to all 14 included records with a task
     term in the title (1942, 186, 261, 296, 2085, 2168, 2391, ...): all 14 satisfy the rule. Rule confirmed by first author.
   * RGB-guided subgroup tagged by regex, then checked by hand: 5 false positives removed
     (1495 "reference-based" used as contrast; 1632/3376 physics-guided; 2564 edge-guided inpainting;
     3092 RGB used only at training time -> thermal-only at inference). Final subgroup: 23 records.

## Amendment 2 (2026-11-05): known-item sensitivity check and supplementary search
 - The 90 references of the submitted manuscript were matched (fuzzy title >= 0.85) against the 3,714 screened records.
   In-scope primary DL restoration studies cited in the manuscript: 11. Retrieved by the search: 8 (all INCLUDED).
   Missed: DEAL (CVPR 2025), Real-infraredSR (Opt. Express 2023), Rivadeneira et al. (VISAPP 2020).
   Also missed (survey, not counted): Wang et al. "Infrared Image Enhancement: A Review" (JSTARS 2025).
   Cause (verified on OpenAlex abstracts): abstracts use only "network(s)" / "adversarial learning", not the
   method-block phrases. Relative recall of the original strategy ~ 8/11 primary studies (73 %).
 - Remedy: supplementary search (sr_harvest_supp.py) with the same IR and TASK blocks and a broadened METHOD block
   (network(s), adversarial, learning-based, self-supervised, unsupervised, data-driven, learned, Mamba, state space,
   machine learning) NOT the original method block. New records are screened with the same rules.
 - Records found by other methods (manuscript reference list, backward citations of included surveys) are reported
   in the PRISMA 2020 "other methods" column.
 - Colorization (456) and translation (410) papers cited in the manuscript remain excluded (E3) by design.
 - Supplementary searches run 2026-11-05: A (broadened METHOD, NOT original) OpenAlex 1,843 + arXiv 210;
   B (broadened TASK incl. restore/degradation, NOT original TASK) OpenAlex 938 + arXiv 156.
   After de-duplication against the main set and each other: 2,744 new records (idx 3714-6457), file supp_all.json.
 - Screening of new records: same metadata rules; title rule (sr_screen.py, reconstructed; re-applied to the main set
   it would have auto-excluded 0 of the 410 included/full-text records); additional abstract rule: records whose title
   AND abstract contain no restoration/enhancement term -> E3 (E3-absrule).
   Validation: random 100 of the title-rule exclusions -> 0 false exclusions; random 100 of the abstract-rule exclusions
   -> 1 false exclusion (DEAL; abstract says "recover"/"degradations"). A targeted rescue pass over the 94 abstract-rule
   exclusions mentioning degradation/quality/correction rescued 7 records (3 included incl. DEAL, 4 to full text).
   Remaining 548 records screened manually (title + abstract; title only if no abstract).
 - Result of supplementary searches: 124 new included, 36 to full text, 19 surveys. Known-item check after amendment:
   DEAL, Real-infraredSR, the Sensors 2022 domain-transfer paper all retrieved; Rivadeneira VISAPP 2020 -> other methods.
 - Combined: 6,458 records screened, 507 included (41 in the RGB-guided subgroup), 63 pending full text.

## Full-text stage (2026-11-06)
 - Sought: 66 (63 undecidable from title/abstract + 3 included without abstract for verification). Not retrieved: 14
   (incl. 4446, for which a wrong file was saved). Assessed: 52 (+3 verified).
 - Result: 25 included (+3 confirmed), 8 E1 (classical / sparse / compressed sensing / optimisation), 5 E2 (NIR or
   chemical IR imaging), 8 E3 (translation, visible output, LST product, IQA), 1 E3 (classical enhancement + detection),
   1 survey, 1 E5 (4940 superseded by journal version 5119).
 - Decisions applied consistently with the rules above: generic restoration methods evaluated on thermal IR are included
   (e.g. 1215, 3564, 5049); task-coupled studies where the restoration network is proposed (4247, 4383, 4703, 4828, 4982)
   are included; optical-digital co-design with a learned restoration stage is included (1526, 5128).
 - FINAL: 6,458 records screened; 532 studies included (45 RGB-guided subgroup); 58 surveys as background.

## Note added 2026-11-10: result of the Amendment-1 title-rule validation (main set)
 - The 150-title validation sample (g2_validation_sample.json) contained 1 false exclusion: record 3600
   (3M-TI, RGB-guided thermal SR by diffusion, arXiv 2025), rescued and INCLUDED. False-exclusion rate 1/150 = 0.7 %
   (exact 95 % CI 0.02-3.7 %).
 - Pooled with the supplementary title-rule sample (0/100): 1/250 = 0.4 % (95 % CI 0.01-2.2 %) -> expected ~12
   (upper bound ~69) relevant records among the 3,126 title-rule exclusions.
   Abstract rule: 1/100 (DEAL, rescued) -> expected ~6 (upper bound ~35) among 644.
 - Deviation from protocol: IEEE Xplore and Scopus (Information sources 3-4) were NOT searched; the reported
   search covers OpenAlex and arXiv only. Pending decision by the first author (run them, or report as a deviation).

## Amendment 3 (2026-11-10/11): IEEE Xplore and Scopus searched (closes the deviation noted above)
 - Query = union of the main and both supplementary queries: IR AND (TASK OR TASK_broadened) AND (METHOD OR METHOD_broadened), 2016-2026.
 - IEEE Xplore (field Abstract), 2026-11-10: 847 records; 779 already among the 6,458 screened (92 %); 68 new -> 5 included, 1 to full text,
   62 excluded (supp3/ieee_new_screened.tsv, ieee_search_log.json). No term-limit truncation (6 sub-queries gave the same union).
 - Scopus (TITLE-ABS-KEY), 2026-11-11: 5,221 records. The same automated rules were applied first (metadata/type 192, reviews to background 61,
   title rule 2,750, abstract rule 106); of the remaining 2,112, 1,574 were duplicates of screened records and 538 were new.
   Manual screening of the 538 (title/abstract, AI-assisted as in Stage 1): 59 included (6 RGB-guided), 15 to full text, 443 E3, 11 E1, 1 E2,
   1 survey, 8 duplicates of IEEE-new / existing records found by fuzzy title (supp3/scopus_new_screened.tsv, scopus_search_log.json).
 - Combined new: 64 included (59 Scopus + 5 IEEE), 16 to full text. Rivadeneira et al. (VISAPP 2020) is retrieved by Scopus and no longer
   counted under "other methods".
 - Most Scopus-only includes are Chinese-language journals (Infrared and Laser Engineering, Laser & Optoelectronics Progress, Proc. CSEE ...)
   and SPIE proceedings that OpenAlex did not match with the query terms.
 - Planned: first-author verification of a random 10 % sample of the 538 Scopus decisions (as in Stage 1) and full text for the 16 records; both done on 2026-11-11 (next items).
 - Verification of the Scopus screening (2026-11-11): blinded random 10 % sample (n = 54, seed 20261111, supp3/scopus_check_BLIND.csv)
   screened by the first author. Agreement 52/54 (96.3 %), Cohen's kappa 0.90 (I/E/FT); include-or-full-text vs exclude 98.1 %, kappa 0.95.
   Both disagreements were first-author FT: k=412 (multi-image thermal SR CNN) -> INCLUDED (abstract sufficient);
   k=243 (webcam + YOLO, thermal colormap only for display, no thermal sensor) -> EXCLUDED (E2/E3).
 - Charting verification (40 included studies) -> charting_check_RESULT.txt.
 - Full-text / extended-abstract stage for the 16 records (2026-11-11; supp3/fulltext_stage2.tsv): 4 included (2 RGB-guided),
   7 E1, 3 E3, 1 survey, 1 not retrieved. 
 - UPDATED TOTALS (all four databases): identified 13,099 (OpenAlex 6,500; arXiv 531; IEEE Xplore 847; Scopus 5,221); duplicates 2,934;
   removed by metadata/automation rules 7,346 (metadata/type/language 613, reviews to background 107, title rule 5,876, abstract rule 750);
   screened manually 2,819; excluded at title/abstract 2,169; eligible 650 (charted from abstract 571, full text sought 79);
   not retrieved 15; assessed 64; excluded at full text 35 (not DL 15, not thermal 5, other task 12, survey 2, superseded 1);
   INCLUDED 600 (RGB-guided subgroup 53); surveys used as background 60. Citation searching: 1 record (Rivadeneira VISAPP 2020),
   now also retrieved by Scopus, so 0 additional.
