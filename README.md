# Connectome evolution and schizophrenia: a small reproduction on open data

In 2019, van den Heuvel and colleagues compared human and chimpanzee connectomes and found that the connections only humans have overlap with the brain regions affected in schizophrenia. I wanted to understand how that kind of analysis is built, step by step, so this project rebuilds its main parts in Python on data that anyone can download.

The project has three parts:

1. **Human connectome on real data.** Group structural connectivity from HCP diffusion MRI and functional connectivity from HCP resting-state fMRI (68 Desikan-Killiany regions). I compute degree, hubs, a weighted rich-club curve and structure-function coupling per region.
2. **Comparison with schizophrenia and genetics on real data.** ENIGMA schizophrenia cortical thickness effect sizes (FreeSurfer-based, van Erp et al. 2018) and Allen Human Brain Atlas expression of genes near the schizophrenia GWAS loci. Every map-to-map comparison is tested with a spin test written for this project.
3. **Cross-species method, checked on simulated data.** A way to call human-specific connections from two groups of noisy subject connectomes. I could not get chimpanzee scans here, so the chimpanzee group is simulated from the real human connectome with planted differences, and I measure how many of them each method finds.

## How this project was made

I made this project with the help of Claude, an AI assistant from Anthropic. I chose the question. Claude designed the analysis, wrote the code and the tests, and wrote the first version of this README. I read the results and figures, checked whether they made biological sense, and asked for changes when something looked wrong. When this README says "I", it means this shared work, but the code and most of the analysis choices are Claude's.

## Results

### Hubs and rich club
The 12 regions with the highest degree (top 15%) are precuneus, superior frontal, superior parietal, isthmus cingulate and insula in both hemispheres, plus left rostral middle frontal and right lateral orbitofrontal. These are the usual hub regions reported for this atlas, which was a good first check that I read the matrix correctly.

The binary rich-club curve stayed at 1 for this dense network (31% of all possible connections are present), so it says nothing. The weighted version shows a modest rich club: hub regions are more strongly connected to each other than in networks with the same wiring and shuffled weights, for degree 23 to 32 (normalised coefficient up to 1.17, p < 0.05 uncorrected, 2000 shuffles).

![degree](figures/degree.png)

### Do these maps follow schizophrenia thinning?

| map | Spearman rho with SCZ thinning | spin p (10,000 rotations) |
|---|---|---|
| degree (DWI) | 0.19 | 0.21 |
| SC-FC coupling (DWI + rs-fMRI) | -0.03 | 0.81 |
| risk-gene expression (151 genes, AHBA) | 0.16 | 0.45 |

None of them is significant. Hubs are a bit more thinned on average (d = 0.31 vs 0.28), but at 68 regions and with the spatial structure taken into account, that difference could easily come from chance. For the risk genes I also compared against 10,000 random gene sets of the same size: p = 0.09.

I do not see this as a failure. The 2019 paper used connections that differ between species, not general hub maps, and it compared them with dysconnectivity rather than thickness. So these are different questions, and a negative answer here is useful: in this data, being a hub or expressing risk genes alone is not enough to predict where the cortex thins.

![maps vs thinning](figures/maps_vs_thinning.png)
*Red dots are the 12 hub regions.*

### Finding human-specific connections

Simulation setup: 40 human subjects, 5 to 40 chimpanzees, 30 planted human-specific connections and 15 chimpanzee-specific ones, 30 repeats. Tractography misses weak connections more often than strong ones, so the chance to detect a true connection goes from 0.55 (weakest) to 0.95 (strongest) in humans and from 0.45 to 0.85 in chimpanzees, because chimpanzee scans are usually fewer and of lower quality. Every absent connection shows up as a false positive with probability 0.05.

| method | chimps | recall | precision | false calls |
|---|---|---|---|---|
| present in 60% of humans, not 60% of chimps | 20 | 0.86 | 0.15 | 152 |
| Fisher exact test + FDR | 20 | 0.97 | 0.91 | 3.0 |
| Fisher + FDR + seen in < 25% of chimps | 20 | 0.97 | 0.99 | 0.5 |
| Fisher + FDR + seen in < 25% of chimps | 10 | 0.71 | 0.98 | 0.5 |
| Fisher + FDR + seen in < 25% of chimps | 5 | 0.13 | 0.97 | 0.2 |

![detection](figures/crossspecies_detection.png)

Three things I took from this:
- The simple threshold approach mostly finds weak connections that are just harder to see in the noisier chimpanzee data. 85% of its calls are wrong.
- The Fisher test alone gets *worse* with more chimpanzees (precision 0.97 at 5, 0.85 at 40). With enough animals it becomes sensitive to the small, general quality gap between species, and shared connections start to look "human-specific". Adding the condition that the connection must be rare in chimpanzees fixes this.
- Below about 10 animals almost nothing is found. The number of chimpanzees, not the number of humans, limits this kind of study.

### Does the whole chain work?
Last check: plant the human-specific connections only in the 20 most thinned regions (scenario A) or anywhere (scenario B), then run detection, count human-specific connections per region and spin-test that count against the real thinning map. In A, all 30 repeats were significant (mean rho 0.47). In B, none were (mean rho 0.03). So the pipeline finds an overlap when there is one, and does not make one up when there is not. With real chimpanzee data, the same code would run unchanged.

## What was harder than I expected
- **Missing regions broke a null distribution without any error.** The Allen atlas has no samples for right frontal pole and right temporal pole. My random-gene null produced NaN correlations, the comparison `null >= observed` was then always False, and the risk genes looked significant at p = 0.0001. After masking those two regions properly, p became 0.09. Since then I always look at a null distribution before I look at the p-value.
- **The binary rich club was flat**, which I first took for a bug. It is a property of dense networks; the weighted version is the right tool here.
- **The spin test.** Rotating the centroids is easy. Making sure each rotated region is matched to exactly one original region (Hungarian algorithm), and that the right hemisphere gets the mirror image of the left rotation, took more care. There is a test for it.

## Limitations
- No raw images were processed here. The connectomes and thickness values come already processed (HCP pipelines, FreeSurfer in each ENIGMA site). Processing raw DWI and fMRI with FSL, MRtrix or fMRIPrep is the next thing I want to learn properly.
- 68 regions is a coarse atlas. Spatial nulls have little power at this scale.
- The chimpanzee part is simulated. It shows that the method behaves, not anything about real chimpanzees.

## How to run

```bash
pip install -r requirements.txt
bash scripts/get_data.sh           # ENIGMA Toolbox repo + Allen atlas table, about 260 MB
python -m pytest tests             # 4 tests, about 1 second
python scripts/run_analysis.py     # about 1 minute; --quick for a faster check
```

Results are written to `results/` (tables and `summary.json`) and figures to `figures/`. Tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, nibabel 5.5, statsmodels 0.15.

```
src/evoconn/
  data.py          loading HCP connectomes, ENIGMA maps, AHBA, fsaverage5 surfaces
  network.py       degree, hubs, rich club (binary and weighted), SC-FC coupling
  spin.py          spin test with Hungarian matching
  genes.py         gene-set expression score and random gene-set null
  crossspecies.py  simulation and three ways to call species-specific connections
  plotting.py      cortical surface maps with matplotlib only
scripts/
  get_data.sh, run_analysis.py
tests/
  test_methods.py
```

## Data and references
- Larivière S. et al. (2021) The ENIGMA Toolbox: multiscale neural contextualization of multisite neuroimaging datasets. *Nature Methods* 18, 698-700. HCP connectomes, ENIGMA summary statistics, surfaces (BSD-3 licence).
- van Erp T.G.M. et al. (2018) Cortical brain abnormalities in 4474 individuals with schizophrenia and 5098 control subjects. *Biological Psychiatry* 84, 644-654.
- Hawrylycz M.J. et al. (2012) An anatomically comprehensive atlas of the adult human brain transcriptome. *Nature* 489, 391-399.
- Schizophrenia Working Group of the PGC (2014) Biological insights from 108 schizophrenia-associated genetic loci. *Nature* 511, 421-427.
- van den Heuvel M.P. et al. (2019) Evolutionary modifications in human brain connectivity associated with schizophrenia. *Brain* 142, 3991-4002.
- van den Heuvel M.P. & Sporns O. (2011) Rich-club organization of the human connectome. *J Neurosci* 31, 15775-15786.
- Opsahl T. et al. (2008) Prominence and control: the weighted rich-club effect. *Phys Rev Lett* 101, 168702.
- Alexander-Bloch A.F. et al. (2018) On testing for spatial correspondence between maps of human brain structure and function. *NeuroImage* 178, 540-551.
- Váša F. et al. (2018) Adolescent tuning of association cortex in human structural brain networks. *Cerebral Cortex* 28, 281-294.
- Baum G.L. et al. (2020) Development of structure-function coupling in human brain networks during youth. *PNAS* 117, 771-778.
