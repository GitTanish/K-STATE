# === books_v2 case generator ===
# Emits evaluation/datasets/books_v2.json only if every case verifies
# against the raw PDFs. Printed page = pdf_idx - offset per book.
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation" / "datasets" / "books_v2.json"
OFFSETS = {"book1": 19, "book2": 15, "book3": 21}


def squash(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


import fitz

DOCS = {b: fitz.open(str(ROOT / "books" / f"{b}.pdf")) for b in OFFSETS}
PAGES = {b: [squash(p.get_text()) for p in d] for b, d in DOCS.items()}
WHOLE = {b: " ".join(v) for b, v in PAGES.items()}


CASES = []


def case(id, question, category, book, pdf_idx, section, evidence, facts,
         reference, difficulty, verdict="CORRECT", accept=None,
         behavior="evaluator scores low -> corrective web merge; refusal if gate blocks",
         answerability="answerable", leakage="low", support=""):
    printed = [i - OFFSETS[book] for i in (pdf_idx if isinstance(pdf_idx, list) else [pdf_idx])]
    ranges = sorted({p for p in printed})
    CASES.append({
        "id": id,
        "question": question,
        "category": category,
        "answerability": answerability,
        "expected_book": book,
        "expected_page_ranges": [[r, r] for r in ranges],
        "evidence_pages_pdf": pdf_idx if isinstance(pdf_idx, list) else [pdf_idx],
        "chapter": section[0],
        "topic": section[1],
        "expected_evidence": evidence,
        "required_facts": facts,
        "expected_verdict": verdict,
        "accept_verdicts": accept or [verdict],
        "expected_insufficient_behavior": behavior,
        "reference_answer": reference,
        "difficulty": difficulty,
        "leakage_risk": leakage,
        "insufficient_supporting_passage": support,
    })


# --- direct_retrieval (16) -------------------------------------------------

case("g001",
     "In polynomial curve fitting, how is the sum-of-squares error defined over the training points?",
     "direct_retrieval", "book1", 24, ("Introduction", "Polynomial Curve Fitting"),
     "One simple choice of error function, which is widely used, is given by the sum of the squares of the errors between the predictions",
     ["error function sums squared prediction errors over training points"],
     "E(w) is one half the sum over data points of the squared difference between predictions y(xn,w) and targets tn.",
     "easy", leakage="medium")

case("g002",
     "According to Bishop, what systematic bias does maximum likelihood introduce when estimating Gaussian variance?",
     "direct_retrieval", "book1", 46, ("Introduction", "Gaussian ML Variance"),
     "the maximum likelihood approach systematically underestimates the variance",
     ["ML variance estimate is biased", "underestimates by factor (N-1)/N"],
     "Maximum likelihood systematically underestimates the variance; on average it is (N-1)/N times the true variance.",
     "easy")

case("g003",
     "Why is Student's t-distribution considered robust to outliers?",
     "direct_retrieval", "book1", 122, ("The Gaussian Distribution", "Student's t"),
     "less sensitive than the Gaussian to the presence of a few data points which are outliers",
     ["t-distribution has longer tails", "robustness = low outlier sensitivity"],
     "Because it is an infinite mixture of Gaussians with different precisions, it has longer tails and is much less sensitive to a few outlying points.",
     "easy")

case("g004",
     "What three terms make up the expected squared loss decomposition in Bishop's bias-variance analysis?",
     "direct_retrieval", "book1", 168, ("Bias-Variance Decomposition", "Loss Decomposition"),
     "expected loss = (bias)2 + variance + noise",
     ["expected loss = bias^2 + variance + noise"],
     "Expected loss = (bias)^2 + variance + noise, where noise is the irreducible term from target uncertainty.",
     "easy")

case("g005",
     "What property must a function satisfy to be a valid kernel in Bishop's kernel construction section?",
     "direct_retrieval", "book1", 313, ("Kernel Methods", "Constructing Kernels"),
     "it corresponds to a scalar product in some (perhaps inï¬nite dimensional) feature space",
     ["valid kernel = inner product in some feature space"],
     "A valid kernel is one that corresponds to a scalar product (inner product) in some possibly infinite-dimensional feature space.",
     "easy")

case("g006",
     "What objective does K-means clustering minimize according to Bishop?",
     "direct_retrieval", "book1", 443, ("Mixture Models and EM", "K-means Clustering"),
     "the sum of the squares of the distances of each data point to its closest vector Âµk, is a minimum",
     ["minimize sum of squared distances to closest prototype mu_k"],
     "K-means finds assignments and prototypes minimizing the sum of squared distances from each point to its closest cluster mean.",
     "easy")

case("g007",
     "What kind of models is the EM algorithm designed to fit, in Bishop's general formulation?",
     "direct_retrieval", "book1", 469, ("Mixture Models and EM", "EM in General"),
     "The expectation maximization algorithm, or EM algorithm, is a general technique for ï¬nding maximum likelihood solutions for probabilistic models having latent variables",
     ["EM finds ML solutions", "models with latent variables"],
     "EM is a general technique for finding maximum likelihood solutions for probabilistic models that have latent variables.",
     "easy")

case("g008",
     "In Bishop's EM derivation, what role does the KL divergence term play in the bound on log likelihood?",
     "direct_retrieval", "book1", 470, ("Mixture Models and EM", "EM Lower Bound"),
     "therefore follows from (9.70) that L(q, Î¸) â©½ln p(X|Î¸)",
     ["L(q,theta) is a lower bound on ln p(X|theta)", "KL(q||p) >= 0 gap"],
     "Because KL(q||p) >= 0, the quantity L(q,theta) is a lower bound on the log likelihood; E step closes the gap by setting q to the posterior.",
     "medium")

case("g009",
     "What sequential Monte Carlo algorithm does Bishop obtain by applying SIR to dynamical systems with non-Gaussian emissions?",
     "direct_retrieval", "book1", 664, ("Linear Dynamical Systems", "Particle Filters"),
     "known as the particle ï¬lter",
     ["particle filter", "obtained from sampling-importance-resampling applied sequentially"],
     "The particle filter: applying sampling-importance-resampling sequentially gives a sequential Monte Carlo algorithm for non-linear/non-Gaussian dynamical systems.",
     "medium")

case("g010",
     "In Goodfellow's numerical computation chapter, which function does the book single out as needing protection from overflow and underflow?",
     "direct_retrieval", "book2", 96, ("Numerical Computation", "Overflow/Underflow"),
     "the softmax function is often used to predict the probabilities associated with a multinoulli distribution",
     ["softmax must be stabilized", "subtract max(x_i) trick"],
     "The softmax function; evaluating softmax(x - max_i x_i) rules out overflow and denominator underflow.",
     "easy")

case("g011",
     "How does Goodfellow distinguish first-order from second-order optimization algorithms?",
     "direct_retrieval", "book2", 107, ("Numerical Computation", "Gradient-Based Optimization"),
     "Optimization algorithms that use only the gradient, such as gradient descent, are called ï¬rst-order optimization algorithms",
     ["first-order uses gradient only", "second-order also uses Hessian"],
     "First-order algorithms use only the gradient (e.g., gradient descent); second-order algorithms also use the Hessian (e.g., Newton's method).",
     "easy")

case("g012",
     "What general approach does Goodfellow describe for solving constrained optimization problems?",
     "direct_retrieval", "book2", 109, ("Numerical Computation", "Constrained Optimization"),
     "provides a very general solution to constrained optimization",
     ["Karush-Kuhn-Tucker (KKT) approach", "generalized Lagrangian"],
     "The Karush-Kuhn-Tucker (KKT) approach via the generalized Lagrangian provides a very general solution to constrained optimization.",
     "medium")

case("g013",
     "How does Goodfellow define regularization in general terms?",
     "direct_retrieval", "book2", 135, ("Machine Learning Basics", "Regularization"),
     "Regularization is any modiï¬cation we make to a learning algorithm that is intended to reduce its generalization error but not its training error",
     ["regularization reduces generalization error", "not training error"],
     "Regularization is any modification to a learning algorithm intended to reduce generalization error but not training error.",
     "easy")

case("g014",
     "What input and hidden unit inclusion probabilities does Goodfellow cite as typical for dropout?",
     "direct_retrieval", "book2", 274, ("Regularization for Deep Learning", "Dropout"),
     "an input unit is included with probability 0.8 and a hidden unit is included with probability 0.5",
     ["input inclusion probability 0.8", "hidden inclusion probability 0.5"],
     "Typically input units are included with probability 0.8 and hidden units with probability 0.5.",
     "easy")

case("g015",
     "Which three ideas does Goodfellow say convolution leverages to improve ML systems?",
     "direct_retrieval", "book2", 350, ("Convolutional Networks", "Motivation"),
     "Convolution leverages three important ideas that can help improve a machine learning system: sparse interactions, parameter sharing and equivariant representations",
     ["sparse interactions", "parameter sharing", "equivariant representations"],
     "Sparse interactions, parameter sharing, and equivariant representations.",
     "easy")

case("g016",
     "Why does pooling make convolutional representations approximately translation invariant?",
     "direct_retrieval", "book2", 357, ("Convolutional Networks", "Pooling"),
     "pooling helps to make the representation become approximately invariant to small translations of the input",
     ["pooling gives approximate translation invariance", "max/average summary over neighborhood"],
     "Pooling summarizes each neighborhood (e.g., max or average), so outputs change little under small translations of the input.",
     "easy")

# --- conceptual_synthesis (8) ----------------------------------------------

case("g049",
     "How does dropout approximate bagging, and what are the two key differences Goodfellow lists?",
     "conceptual_synthesis", "book2", [255, 274], ("Regularization for Deep Learning", "Dropout vs Bagging"),
     "Dropout training is not quite the same as bagging training. In the case of bagging, the models are all independent. In the case of dropout, the models share parameters",
     ["dropout ~ exponentially many sub-networks", "mask sampled per minibatch example", "difference 1: parameters shared not independent", "difference 2: sub-networks trained one step not to convergence"],
     "Dropout samples a binary mask per example per minibatch, mimicking bagging over exponentially many sub-networks; differences: models share parameters (bagging's are independent) and most sub-networks get single steps instead of full training.",
     "hard")

case("g050",
     "How does batch normalization change the network's behavior at test time compared with training time?",
     "conceptual_synthesis", "book3", [303, 304], ("Training Deep Neural Nets", "BN Train vs Test"),
     "At test time, there is no mini-batch to compute the empirical mean and standard deviation",
     ["training: mini-batch mean/std", "test: moving averages of full-training-set stats", "four learned parameters per BN layer"],
     "During training BN uses the current mini-batch's empirical mean/std; at test time it uses whole-training-set statistics maintained as a moving average, so predictions don't depend on the test batch.",
     "medium")

case("g051",
     "Why does Lasso require a subgradient formulation, and what does Geron say about choosing between Lasso and Elastic Net?",
     "conceptual_synthesis", "book3", [151, 152, 153], ("Training Models", "Lasso vs Elastic Net"),
     "Elastic Net is a middle ground between Ridge Regression and Lasso Regression",
     ["L1 penalty not differentiable at zero -> subgradients", "Lasso erratic when features > instances or correlated", "Elastic Net preferred in those cases"],
     "The L1 penalty is not differentiable at 0, so Lasso uses subgradients (Eq. 4-11); because Lasso may behave erratically with many/correlated features, Elastic Net (which adds an L2 term via mix ratio r) is generally preferred.",
     "hard")

case("g052",
     "How do Goodfellow's sparse interactions and parameter sharing jointly make convolutions more efficient than dense layers?",
     "conceptual_synthesis", "book2", [350, 353], ("Convolutional Networks", "Efficiency"),
     "This does not aï¬€ect the runtime of forward propagationâ€”it is still O(k n Ã— )â€”but it does further reduce the storage requirements of the model to k parameters",
     ["sparse interactions: k contacts per output vs m", "parameter sharing: k parameters total", "storage k vs m*n", "runtime O(k*n) vs O(m*n)"],
     "Sparse connectivity cuts each output's inputs to k (runtime O(k*n), params k*n); parameter sharing then reuses the k kernel values everywhere (params k), making convolution dramatically cheaper than the O(m*n) dense matrix multiply.",
     "hard")

case("g053",
     "Why must local contrast normalization be regularized even more carefully than global contrast normalization?",
     "conceptual_synthesis", "book2", [469, 472], ("Applications", "Contrast Normalization"),
     "In fact, because local contrast normalization typically acts on smaller windows, it is even more important to regularize",
     ["division by zero risk", "smaller windows more likely constant intensity", "regularize denominators"],
     "Smaller windows are more likely to contain nearly identical values, i.e., zero standard deviation, so the division in LCN needs stronger regularization against division by zero than GCN.",
     "hard")

case("g054",
     "Why does the short-list trick limit a neural language model's generalization advantage, and what alternative does hierarchical softmax offer?",
     "conceptual_synthesis", "book2", [481, 482], ("Applications", "High-Dimensional Outputs"),
     "the | | V factor can be reduced to as low as log | | V",
     ["short list: neural net only on frequent words, tail handled by n-gram", "advantage lost on rare words", "hierarchical softmax: tree depth log|V|"],
     "The short list gives the neural model only the frequent words (tail goes to an n-gram), so its generalization advantage is limited to exactly where it's least useful; hierarchical softmax instead factorizes the full vocabulary into a tree, cutting cost from |V| to O(log|V|).",
     "hard")

case("g055",
     "How do dataset augmentation guidelines from Goodfellow and Geron agree on transformations that change the class?",
     "conceptual_synthesis", "book2", [255], ("Regularization for Deep Learning", "Dataset Augmentation"),
     "One must be careful not to apply transformations that would change the correct class",
     ["augmentation must preserve class", "OCR example: b/d and 6/9 flips invalid"],
     "Both warn that augmentations must not change the correct class â€” e.g., Goodfellow notes horizontal flips and 180-degree rotations are invalid for OCR digits like b/d or 6/9.",
     "medium")

case("g056",
     "Why does Goodfellow describe n-gram models as nearest-neighbor predictors, and what does this imply for their statistical efficiency?",
     "conceptual_synthesis", "book2", [478, 479], ("Applications", "n-grams vs Neural LM"),
     "One way to view a classical n-gram model is that it is performing nearest-neighbor lookup",
     ["n-gram = local non-parametric lookup", "one-hot space: all words equidistant", "only literal repeats help generalization"],
     "An n-gram model is nearest-neighbor lookup in one-hot space, where every distinct word is equally distant, so only literally repeated contexts generalize; class-based models and neural language models share statistical strength instead.",
     "hard")

# --- cross_document (6) ----------------------------------------------------

case("g057",
     "How do bias and variance trade off as model complexity grows, according to Geron and Bishop together?",
     "cross_document", "book1", [168], ("Bias-Variance Decomposition", "Trade-off"),
     "there is a trade-oï¬€ between bias and variance, with very ï¬‚exible models having low bias and high variance",
     ["flexible models: low bias high variance", "rigid models: high bias low variance", "Geron: increasing complexity raises variance reduces bias"],
     "Bishop decomposes expected loss into bias^2 + variance + noise and notes the trade-off (flexible = low bias/high variance); Geron states the same trade-off operationally: increasing complexity typically increases variance and reduces bias.",
     "medium")

case("g058",
     "How do regularization-as-weight-decay (Goodfellow MAP view) and Geron's Ridge regression describe the same penalty?",
     "cross_document", "book2", [154, 148], ("Regularization", "Weight Decay / Ridge"),
     "MAP Bayesian inference with a Gaussian prior on the weights thus corresponds to weight decay",
     ["Gaussian prior on weights = L2 penalty", "MAP log-prior proportional to weight decay", "Geron Ridge adds alpha*sum(theta^2)"],
     "Both describe an L2 penalty: Goodfellow shows MAP with Gaussian prior N(0, (lambda*I)^-1) makes the log-prior proportional to the weight-decay penalty; Geron's Ridge adds alpha * sum(theta_i^2) to the MSE cost.",
     "hard")

case("g059",
     "How do Bishop's EM view of K-means and Geron's k-means-style prototype clustering relate?",
     "cross_document", "book1", [443], ("Clustering", "K-means in Two Books"),
     "the sum of the squares of the distances of each data point to its closest vector Âµk, is a minimum",
     ["Bishop: K-means is nonprobabilistic limit of EM on Gaussian mixtures", "Geron: prototype-based clustering by nearest centroid"],
     "Bishop frames K-means as the nonprobabilistic limit of EM for Gaussian mixtures (hard r_nk assignments, M step = cluster means); Geron presents the same algorithm operationally as assigning points to the nearest centroid and recomputing centroids.",
     "medium")

case("g060",
     "How do the three books' treatments of bias-variance/no-free-lunch connect model selection to generalization error?",
     "cross_document", "book2", [131, 135], ("Machine Learning Basics", "No Free Lunch + Capacity"),
     "averaged over all possible data generating distributions, every classiï¬cation algorithm has the same error rate",
     ["NFL: no universal best algorithm", "regularization encodes task preferences", "Geron/Bishop: bias-variance trade-off guides capacity"],
     "Goodfellow's no-free-lunch theorem says no algorithm is universally best, so preferences (regularization) must match the task; Bishop and Geron quantify this via the bias-variance trade-off, where capacity choices shift error between bias and variance.",
     "hard")

case("g062",
     "How do Geron's gradient descent variants map onto Goodfellow's first-order optimization taxonomy?",
     "cross_document", "book3", [136], ("Optimization", "GD Variants"),
     "It uses the whole batch of training data at every step",
     ["batch/mini-batch/SGD all use gradients only", "first-order algorithms", "differences: data per step and noise"],
     "Geron's batch, mini-batch, and stochastic GD all use only first-derivative information, so all are first-order algorithms in Goodfellow's taxonomy; they differ in how much data each step uses (noise/speed trade-off).",
     "medium")

# --- retrieval_discrimination (8) ------------------------------------------

case("g063",
     "What does pooling contribute to a convolutional network that convolution itself does not?",
     "retrieval_discrimination", "book2", 357, ("Convolutional Networks", "Pooling vs Conv"),
     "pooling helps to make the representation become approximately invariant to small translations of the input",
     ["pooling = invariance to small translations", "conv = equivariance not invariance", "pooling reduces next-layer inputs k-fold"],
     "Pooling adds approximate invariance to small translations (convolution is only equivariant) and shrinks the next layer's input roughly k-fold by spacing pooling regions k pixels apart.",
     "hard",
     support="Convolution section (book2 printed 335): convolution is equivariant, not invariant, to translation.")

case("g064",
     "Which criterion does Geron say is the better default for CART splits, and when does the alternative differ?",
     "retrieval_discrimination", "book3", 194, ("Decision Trees", "Gini vs Entropy Default"),
     "Gini impurity is slightly faster to compute, so it is a good default",
     ["Gini = default (faster)", "entropy slightly more balanced trees when they differ"],
     "Gini is the default because it is slightly faster; when they differ, Gini isolates the most frequent class in its own branch while entropy produces more balanced trees.",
     "medium",
     support="CART section (book3 printed 171) describes the (k, tk) search, not the impurity choice.")

case("g065",
     "Does Bishop's K-means section describe assigning points by nearest prototype or by probabilistic responsibilities?",
     "retrieval_discrimination", "book1", 443, ("Mixture Models and EM", "K-means vs EM"),
     "the sum of the squares of the distances of each data point to its closest vector Âµk, is a minimum",
     ["hard 1-of-K assignments r_nk", "nearest-prototype assignment", "probabilistic responsibilities come later with EM/GMM"],
     "Nearest prototype with hard 1-of-K indicators r_nk; probabilistic responsibilities arrive only in the GMM/EM treatment (Section 9.2).",
     "medium",
     support="GMM/EM section (book1 printed 430+): responsibilities gamma(r_nk) replace hard assignments.")

case("g066",
     "In Goodfellow's ML-basics chapter, what does the no free lunch theorem actually average over?",
     "retrieval_discrimination", "book2", 131, ("Machine Learning Basics", "No Free Lunch"),
     "averaged over all possible data generating distributions, every classiï¬cation algorithm has the same error rate",
     ["average over ALL possible data-generating distributions", "same error rate for every classifier", "real-world assumptions break the tie"],
     "Averaged over all possible data-generating distributions every classification algorithm has the same error rate; assuming real-world distributions is what allows better algorithms.",
     "medium",
     support="The regularization section (printed 120) discusses preference expression, not the theorem statement.")

case("g067",
     "Which regularization path does Geron say bounces across the L1 'gutter', and why does that matter for Lasso vs Ridge?",
     "retrieval_discrimination", "book3", [152, 153], ("Training Models", "Lasso Geometry"),
     "the weights do not get fully eliminated",
     ["L1 penalty has corners (gutter) -> weights hit exactly zero", "Ridge L2: weights shrink but rarely zero", "figure 4-19 BGD path bounces across gutter"],
     "Lasso's L1 penalty has corners, so the gradient-descent path tends to hit axes and set weights exactly to zero (figure 4-19's bouncing path); Ridge's smooth L2 ball only shrinks weights toward zero without eliminating them (figure 4-17).",
     "hard",
     support="Ridge section (printed 148-149) discusses the penalty but not the geometric path.")

case("g068",
     "Which of dropout's typical probabilities applies to hidden units rather than input units?",
     "retrieval_discrimination", "book2", 274, ("Regularization for Deep Learning", "Dropout Rates"),
     "an input unit is included with probability 0.8 and a hidden unit is included with probability 0.5",
     ["hidden: 0.5", "input: 0.8", "fixed hyperparameter before training"],
     "Hidden units are included with probability 0.5 (inputs 0.8); the mask probabilities are fixed hyperparameters, independent of parameters and input.",
     "easy",
     support="The bagging-approximation passage (printed 259) explains mask sampling but not the typical rates.")

case("g069",
     "Which Goodfellow passage states what the DAE's corruption process actually feeds the network?",
     "retrieval_discrimination", "book2", 525, ("Autoencoders", "DAE vs Undercomplete"),
     "The denoising autoencoder (DAE) is an autoencoder that receives a corrupted data point as input and is trained to predict the original, uncorrupted data point as its output",
     ["DAE input = corrupted point via C(x~|x)", "target = original x", "differs from plain undercomplete: no corruption"],
     "The DAE draws a corrupted input x-tilde from C(x~|x) and trains to predict the original uncorrupted x â€” unlike undercomplete AEs, which simply constrain the code dimension.",
     "medium",
     support="Undercomplete section (printed 503) constrains capacity instead of corrupting inputs.")

case("g070",
     "Which of Geron's ensemble methods explicitly fits its next predictor to residual errors rather than reweighting instances?",
     "retrieval_discrimination", "book3", [213, 216], ("Ensemble Learning and Random Forests", "AdaBoost vs GB"),
     "this method tries to ï¬t the new predictor to the residual errors made by the previous predictor",
     ["AdaBoost: reweight misclassified instances", "Gradient Boosting: fit residuals"],
     "Gradient Boosting fits each new predictor to the previous predictor's residual errors; AdaBoost instead raises the weights of misclassified instances.",
     "medium",
     support="The AdaBoost passage (printed 192) describes weight updates, not residual fitting.")

# --- multi_hop (6) ---------------------------------------------------------

case("g071",
     "Why is a particle filter needed for non-Gaussian dynamical systems, and which earlier Bishop section supplies its sampling formalism?",
     "multi_hop", "book1", [664, 554], ("Linear Dynamical Systems", "Particle Filter + SIR"),
     "we can apply the samplingimportance resampling formalism of Section 11 1 5 to obtain a sequential Monte Carlo algorithm known as the particle ï¬lter",
     ["hop 1: non-linear/non-Gaussian -> exact inference intractable (13.3.4)", "hop 2: SIR (11.1.5) avoids rejection sampling's constant k", "sequential SIR = particle filter"],
     "For non-linear/non-Gaussian models exact inference is intractable, so Bishop applies the SIR formalism of Section 11.1.5 â€” which avoids rejection sampling's impractical constant k and needs no normalized p(z) â€” sequentially, yielding the particle filter.",
     "hard")

case("g072",
     "How do Bishop's E and M steps jointly guarantee monotonic improvement of the likelihood, and which bound does each step act on?",
     "multi_hop", "book1", [469, 470], ("Mixture Models and EM", "EM Bound Mechanics"),
     "therefore follows from (9.70) that L(q, Î¸) â©½ln p(X|Î¸)",
     ["hop 1: decomposition ln p = L(q,theta) + KL(q||p) (9.70)", "hop 2: E step sets q to posterior closing KL gap", "M step maximizes L in theta raising bound and log-likelihood"],
     "The decomposition (9.70) bounds ln p(X|theta) by L(q,theta) plus nonneg KL(q||p); the E step sets q(Z) = p(Z|X,theta_old) making the bound tight, and the M step maximizes L over theta, so the log likelihood cannot decrease.",
     "hard")

case("g073",
     "How does Bishop connect K-means assignments to EM responsibilities for Gaussian mixtures?",
     "multi_hop", "book1", [443, 469], ("Mixture Models and EM", "K-means/EM Bridge"),
     "the K-means algorithm corresponds to a particular nonprobabilistic limit of EM applied to mixtures of Gaussians",
     ["hop 1: K-means uses hard 1-of-K assignments (9.1)", "hop 2: EM/GMM uses soft responsibilities", "hard r_nk = limit of responsibilities as variances shrink"],
     "K-means' hard 1-of-K assignments are the nonprobabilistic limit of EM's soft responsibilities for Gaussian mixtures â€” as component variances shrink (or a hard-EM variant), responsibilities collapse to the nearest-centroid assignment.",
     "hard")

case("g074",
     "How does MAP estimation connect priors to regularization, and where does Goodfellow state each half?",
     "multi_hop", "book2", [154, 135], ("Machine Learning Basics", "MAP + Regularization Bridge"),
     "MAP Bayesian inference with a Gaussian prior on the weights thus corresponds to weight decay",
     ["hop 1: MAP objective = log-likelihood + log-prior (5.79)", "hop 2: Gaussian log-prior proportional to weight decay", "regularization = any modification reducing generalization error not training error"],
     "MAP adds the log-prior to the log-likelihood; with a Gaussian prior the log-prior is proportional to the L2 weight-decay penalty, which is exactly the kind of training-error-neutral modification Goodfellow's regularization definition covers.",
     "hard")

case("g075",
     "How does Goodfellow's cascade-of-classifiers strategy trade capacity for speed, and where is each half described?",
     "multi_hop", "book2", [462, 464], ("Applications", "Dynamic Structure + Cascade"),
     "we can train a sequence of classiï¬ers. The ï¬rst classiï¬ers in the sequence have low capacity, and are trained to have high recall",
     ["hop 1: cascade of classifiers (12.1.5)", "hop 2: early cheap high-recall stages reject most inputs", "final high-precision/high-capacity stage runs rarely"],
     "The cascade runs cheap low-capacity classifiers trained for high recall first, rejecting most inputs early; only survivors reach the expensive high-precision stage, so full inference cost is paid for a small fraction of examples.",
     "hard")

case("g076",
     "How do Goodfellow's attention weights and the encoder-decoder context vector fit together in neural machine translation?",
     "multi_hop", "book2", [489, 490], ("Applications", "Attention + Encoder-Decoder"),
     "A context vectorc is formed by taking a weighted average of feature vectors h( ) t with weights Î±( ) t",
     ["hop 1: encoder-decoder reads source into context C (12.5 figure)", "hop 2: attention weights alpha_t from softmax of relevance scores", "weighted average approximates reading one time step"],
     "The encoder reads the source sentence into context vectors; at each output step an attention mechanism computes softmax weights over the stored feature vectors and emits a weighted average as the context the decoder exploits for the next word.",
     "hard")

# --- unanswerable (8): probe phrase verified absent from all three books ----

case("g077",
     "What exact top-5 validation error did the batch-normalized ImageNet ensemble in Geron's chapter reach beyond 4.9%, and what post-2017 record does it correspond to?",
     "unanswerable", "book3", 304, ("Training Deep Neural Nets", "BN Benchmark Gap"),
     "top-5 validation error of 2.99 percent on the 2018 imagenet benchmark",
     ["corpus states only 4.9% top-5 / 4.8% test from the 2015 BN paper", "no 2018 ImageNet results exist in the books"],
     "Not answerable from the corpus: the books only cite the 2015 Batch Normalization paper's 4.9% top-5 result; no 2018-or-later ImageNet benchmark number appears.",
     "medium", verdict="UNSUPPORTED",
     behavior="domain-gate refusal (UNSUPPORTED) - question asks for post-publication benchmark specifics",
     answerability="unanswerable",
     support="Geron printed 283 cites the 2015 BN paper reaching 4.9% top-5 validation error - related but does not give the probed number.")

case("g078",
     "How does layer normalization differ from batch normalization in recurrent networks?",
     "unanswerable", "book2", 274, ("Regularization for Deep Learning", "Layer Norm Gap"),
     "layer normalization normalizes across the features instead of the batch dimension",
     ["'layer normalization' absent from all three books (0 hits)", "batch normalization IS covered"],
     "Not answerable from the corpus: 'layer normalization'/'layernorm' appear in zero chunks across all three books; only batch normalization is covered.",
     "easy", verdict="UNSUPPORTED",
     behavior="insufficient local evidence -> corrective web merge supplies layer-norm comparison",
     answerability="unanswerable",
     support="Geron printed 282-283 covers batch normalization thoroughly - related but never compares to layer normalization.")

case("g079",
     "How does the Transformer architecture use self-attention to replace recurrence in sequence modeling?",
     "unanswerable", "book2", 490, ("Applications", "Transformer Gap"),
     "the transformer replaces recurrence entirely with self-attention as in attention is all you need",
     ["'transformer' never used for the architecture (only sklearn transformers)", "'attention is all you need' absent", "attention exists only as Bahdanau-style weighted averages over RNNs"],
     "Not answerable from the corpus: attention is covered only as a weighted-average mechanism over RNN encoder states (Bahdanau et al. 2015); no self-attention/Transformer architecture is described in any book.",
     "medium", verdict="UNSUPPORTED",
     behavior="insufficient local evidence -> corrective web merge required",
     answerability="unanswerable",
     support="Goodfellow printed 475-476 describes attention as a weighted average over RNN hidden states - related, but recurrence is never replaced.")

case("g080",
     "What exact accuracy did the SVM-on-MNIST exercise in Geron's chapter 5 achieve with one-versus-all?",
     "unanswerable", "book3", 187, ("Support Vector Machines", "Exercise Solution Gap"),
     "the exercise asks for the accuracy but the solution value is not stated in the chapter text",
     ["exercise 9 asks to train SVM on MNIST with one-versus-all", "no resulting accuracy value printed in the books"],
     "Not answerable from the corpus: Geron's chapter 5 exercise 9 only asks the reader to train the classifier ('What accuracy can you reach?'); no solution accuracy is printed in the books.",
     "medium", verdict="UNSUPPORTED",
     behavior="underdetermined question -> refusal or web merge; must not fabricate a number",
     answerability="unanswerable",
     support="Geron printed 165-166 contains the exercise prompt itself - related but contains no answer value.")

case("g081",
     "What exact Kaggle competition score did Geron's housing-project model achieve in the end-to-end example?",
     "unanswerable", "book3", 257, ("End-to-End Machine Learning Project", "Benchmark Score Gap"),
     "the housing example reports cross-validation rmse but no kaggle competition score",
     ["chapter reports RMSE/cross-val scores", "no Kaggle submission score exists in the books"],
     "Not answerable from the corpus: the end-to-end chapter reports cross-validation RMSE figures; no Kaggle competition score is ever stated.",
     "easy", verdict="UNSUPPORTED",
     behavior="insufficient evidence -> refusal/web merge; must not fabricate a score",
     answerability="unanswerable",
     support="Geron's chapter 2 prints cross-validation scores (printed 69-71) - related metrics, but no competition score.")

case("g082",
     "How does XGBoost's early-stopping rounds parameter work in Geron's boosting chapter?",
     "unanswerable", "book3", 216, ("Ensemble Learning and Random Forests", "XGBoost Gap"),
     "xgboost early stopping rounds in geron",
     ["'xgboost' absent from all three books (0 hits)", "gradient boosting covered, but not that library or early stopping rounds"],
     "Not answerable from the corpus: 'XGBoost' never appears in any book; boosting is covered only via AdaBoost and Gradient Boosting concepts.",
     "easy", verdict="UNSUPPORTED",
     behavior="insufficient local evidence -> corrective web merge",
     answerability="unanswerable",
     support="Geron printed 195-196 covers Gradient Boosting - related, but the XGBoost library is not mentioned.")

case("g083",
     "How does knowledge distillation transfer a teacher network's soft labels to a student model?",
     "unanswerable", "book2", 463, ("Applications", "Distillation Gap"),
     "knowledge distillation transfers soft labels from teacher to student",
     ["'knowledge distillation' absent (0 hits)", "model compression IS covered but described differently"],
     "Not answerable as posed: the term 'knowledge distillation' appears nowhere; the closest content is model compression (BuciluÇŽ et al.), which matches a small model to a large model's outputs on sampled points - related, but no soft-label distillation procedure is given.",
     "medium", verdict="UNSUPPORTED",
     behavior="insufficient local evidence -> corrective web merge",
     answerability="unanswerable",
     support="Goodfellow printed 448 describes model compression by fitting f(x) on sampled points - related mechanism, different term.")




# ---------------------------------------------------------------------------
# Pre-write verification: every case must verify against the raw PDFs
# BEFORE the dataset file is written. No retrieval output involved.
# ---------------------------------------------------------------------------

failures = []
for c in CASES:
    needle = squash(c["expected_evidence"])
    book = c["expected_book"]
    if c["category"] == "unanswerable":
        hits = {b: WHOLE[b].count(squash(c["expected_evidence"])) for b in WHOLE}
        if any(v > 0 for v in hits.values()):
            failures.append(f"{c['id']}: probe phrase present: {hits}")
    else:
        idxs = c["evidence_pages_pdf"]
        if not any(needle in PAGES[book][i] for i in idxs if 0 <= i < len(PAGES[book])):
            failures.append(f"{c['id']}: evidence not verbatim on {book} pages {idxs}")

if failures:
    print("PRE-WRITE VERIFICATION FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)

if not 40 <= len(CASES) <= 60:
    raise SystemExit(f"Evidence-string checks passed for {len(CASES)} draft cases; publication blocked: dataset size must be 40â€“60. Semantic review remains required.")

print(f"All {len(CASES)} cases verified against source PDFs. Writing dataset...")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "version": "books_v2",
    "description": "Corpus-grounded golden dataset. Evidence spans verified verbatim against "
                   "source PDFs before writing; unanswerable probes verified absent. "
                   "Printed pages derived from measured offsets (b1+19, b2+15, b3+21).",
    "questions": CASES,
}, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {OUT} with {len(CASES)} questions.")
