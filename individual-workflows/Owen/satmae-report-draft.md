# Classifying EuroSAT with a frozen SatMAE encoder

I adapted SatMAE to classify EuroSAT images, tuned hyperparameters and assessed its performance and time complexity. This task was a little different to the other group members because instead of using a CNN, SatMAE uses a Vision Transform (ViT) to turn an image into numerical features. In the following subsection I will explain how SatMAE works, what it is used for and the process I decided on to adapt it to classify EuroSAT images. In the subsections following that, I will explain the details of how I completed this process and the results I observed.

## 1. Background on SatMAE and identifying my task

SatMAE is a Masked AutoEncoder (MAE) that has been trained on a dataset of individual RGB satellite images called fMoW (functional Map of the World). This dataset contains over one million images from more than 200 countries, designed to help models identify how buildings and land are used. It groups images of the same location taken at different times and uses labelled boxes to mark features such as airports, hospitals and construction sites (Christie et al., 2018)

A MAE is something that takes images with masked patches, turns the visible patches into embeddings (numerical vectors) and uses these to reconstruct the images by predicting the masked patches. It is not inherently a classification tool. I found the visualisation below useful for understanding the structure of a MAE and how it is trained.

![The encoder processes visible patches and the decoder reconstructs masked patches](MAE.png)

*Figure 1. Masked autoencoder training process, from [He et al., Figure 1](https://arxiv.org/abs/2111.06377).*

A Vision Transformer (ViT) splits an image into patches, turns each patch into a vector and adds information about where it came from. Its layers let patches use information from other patches in the image, allowing it to learn relationships between different areas in the image. In a MAE, the ViT is the encoder and reconstructing missing patches is the training process that teaches it to produce useful features.

In Figure 1, the encoder only sees the visible patches. The decoder receives the encoded features and a mask token for each missing patch (positional information so it knows where the patches belong). It predicts the missing pixels to reconstruct the image. The difference between these predictions and the original pixels gives a loss. Backpropagation computes the gradient of this loss with respect to the weights in both the encoder and decoder. The optimiser uses these gradients to take gradient descent steps that update the weights, reduce the loss and arrive at the final model.

SatMAE adapts this idea to satellite imagery. The EuroSAT data our group is working with are RGB images from Sentinel-2, so the starting point I used was the single-image RGB SatMAE checkpoint, which uses a ViT-Large encoder pretrained on fMoW. [Cong et al., SatMAE](https://arxiv.org/abs/2207.08051), [Helber et al., EuroSAT](https://arxiv.org/abs/1709.00029)

To adapt this checkpoint to classify EuroSAT images I decided to freeze the weights of the encoder, use this to create embeddings and train one linear layer to turn the image embeddings into scores for the ten EuroSAT classes. Freezing the encoder let me test how useful the features it produces are for classifying satellite images. It also avoided running backpropagation through ViT-Large (which is computationally costly).

I also found some literature that report results for similar experiments to mine, which I would use as a benchmark. Cong et al. reported **95.74%** top-1 accuracy after fine-tuning SatMAE on RGB EuroSAT. Since I decided to keep the encoder frozen, the closest comparison was the 93.0% top-1 accuracy reported by Sumbul et al. (2025, Table 2) for training a linear classification head on features from a frozen RGB SatMAE ViT-Large encoder. [Cong et al., SatMAE](https://arxiv.org/abs/2207.08051) · [SMARTIES, Section 4.3, Table 2](https://arxiv.org/html/2506.19585v1#S4.T2)

## 2. Using the checkpoint to construct features for EuroSAT images

I downloaded the pretrained SatMAE checkpoint and used its preprocessing pipeline to resize the 64 × 64 EuroSAT RGB tiles to the expected input size of 224 × 224 and normalise their pixel values. I ran the encoder with masking turned off so that it sees the entire image. This provided the output of the class token for each image, which is a list of 1,024 numerical features. Extracting these features for the 21,600 shared training images took 36.68 minutes on my laptop's CPU. I saved the embeddings, labels and image IDs so they all only had to be constructed once. Now I had a structured set of features for each image that I could use for my classification head. [Individual workflow, Sections 1–3](../dst-sprint-2/individual-workflows/Owen/SatMAE.ipynb) · [Checkpoint](https://huggingface.co/MVRL/satmae-vitlarge-fmow-pretrain-800)

## 3. Training the classification head

To predict EuroSAT classes from the image features, I trained a **single**, **fully connected** classification layer using **cross-entropy loss**.

Using only a single layer kept the classifier simple and matched the broad approch used in our benchmark from the SMARTIES paper. Fully connected means that every feature in each image was assigned a weight to connect it to every output. This gave us $1,024 \text{ features} \times 10 \text{ classes} = 10,204 \text{ weights}$. Cross-entropy loss simply means that the loss function used was equal to $- \log{(\text{probability assigned to correct class})}$. These choices are equivalent to applying multinomial logistic regression to the frozen embeddings.

I used the optimiser Adam to train the weights in the classification layer. Within each epoch, I used a fixed mini-batch size of 256 images for updating the weights. This required me to decide what Adam learning rate to use and how many epochs to train it for. I split the group's SatMAE training set into my own training and validation subsets so that at the end of each epoch, I could measure top-1 accuracy on the validation images. This informed me on which combination of learning rate and number of training epochs to use. The visualisation below presents the results from calculating the validation accuracy of 5 different learning rates for up to 150 training epochs. The lower panel is just a zoomed in version of the upper panel.

![Two validation panels showing the five-rate sweep and a zoom above 90 percent accuracy](parameter-sweep-results.png)

*Figure 2. Validation accuracy over the 50-epoch sweep. Dots show the peaks visible in the lower panel, and the star marks the best score across the sweep.*

These results allow us to understand the characteristics of learning rates that are too high and too low and use this to inform our choice between the three more reasonable candidates. The results demonstrate how slow 0.000001 learns, starting at 11.11% and still climbing near epoch 150, from 61.39% at epoch 140 to 62.62% at epoch 150. In the lower panel, the learning rate 10 sometimes reaches around 96%, but repeatedly drops by one or two percentage points between epochs. The 0.003 curve is generally the highest once training gets going and reaches its 150-epoch peak of 96.78% at epoch 143 (marked by the star). However, the accuracy begins to plateau at some point before this and training for 143 epochs may not be ideal. This led me to crown 0.003 as the winning learning rate, but I still had to decide how many epochs to train for. I could have picked the highest point on the curve, but this would have made my choice depend on a single validation score that could partly reflect a short-term fluctuation. So, I looked for the start of the plateau because that was where validation accuracy first settled close to the level it reached eventually but avoids the extra epochs which take more time and bring little sustained improvement. [Individual workflow, Section 4](../dst-sprint-2/individual-workflows/Owen/SatMAE.ipynb)

To make the process repeatable, I wanted to create a concrete decision rule that quantifies where the plateau begins. I used the mean over the final 30 epochs (121-150), which was 96.63%, as a reference for how high the accuracy eventually gets and set a fixed cutoff 0.10 percentage points below it (96.53%). I averaged each epoch's validation accuracy with the previous nine to smooth out individual jumps and identified the epoch at which this trailing average first reaches the fixed cutoff. Intuitively, this rule picks the earliest point where validation accuracy is consistently close to the level it eventually reaches, so any further gains are likely to be small. The visualisation below presents the results of the decision rule for the 0.003 learning rate. 

![Validation accuracy at learning rate 0.003, with the moving average crossing the plateau cutoff at epoch 71](epoch-decision-rule.png)

*Figure 3. The grey line is accuracy at each epoch. The blue line smooths it over ten epochs. The dashed green lines mark the cutoff and its first crossing.*

At epoch 71, the average for epochs 62–71 was 96.54%, just above the 96.53% cutoff.

This gave me 0.003 and 71 epochs for the final fit. Training further would add more computation and could give the classification layer more opportunity to fit patterns that are specific to the training set. [Individual workflow, moving-average analysis](../dst-sprint-2/individual-workflows/Owen/SatMAE.ipynb)

## 5. Testing the final classifier and checking the benchmark

I started a fresh classification layer and trained it for 71 epochs on all 21,600 group training embeddings, including the images I had held out for validation. On the shared test set it acheived 97.24% accuracy (5,251 of 5,400). That was 4.24 percentage points above our SMARTIES benchmark, a surprisingly large gap for the same kind of classifier.

To see whether the choice of split could explain it, I reconstructed the exact train and test set used in the benchmark. I refit a fresh classification layer using only the 21,600 images on their published training list. On the published evaluation list it got 97.06% (5,241 out of 5,400) which still beats the benchmark by 4.06 percentage points. This could be due to a combination of differing choices between my training process and that of Sumbul et al.'s:
- I used Adam, they used AdamW.
- I held the learning rate fixed at 0.003, their protocol started at 0.001 and reduced it by a factor of 10 at epochs 60 and 80.
- I used a batch size of 256, their protocol used 1,024.
- I trained for 71 epochs, selected using my validation plateau rule, their protocol ran for 100 epochs.

Regardless, achieving over 97% accuracy on both splits suggests that the frozen SatMAE embeddings contain enough information for a simple linear classifier to reliably distinguish the EuroSAT classes.

[Individual workflow, Section 5](../dst-sprint-2/individual-workflows/Owen/SatMAE.ipynb) · [Published-split workflow](../dst-sprint-2/individual-workflows/Owen/SatMAE-SMARTIES-Split.ipynb) · [SMARTIES evaluation lists](https://github.com/gsumbul/SMARTIES/tree/main/eval_splits)


## 6. Computational cost and a discussion on practicality

For the process described to be a practical approach to classifying EuroSAT images, we must assess its computational cost.

The most expensive part of the process is extracting the numerical features from each image using the frozen SatMAE encoder. With a fixed image size and the encoder we used the extraction cost grows roughly linearly with the number of images. In my run, I measured it to extract features of on average 9.82 images per second. For the size of our data (21,600 training images) this took 36.68 minutes on my laptop's CPU. Scaling this to 1000x the size with the same CPU setup, this would take 611 hours (25.5 days) to extract features from 21.6 million images. To cache the constructed features, we would require 88.5GB of storage. I would hope that someone aiming to acheive this has a more powerful laptop than I do! In practice, one would distribute feature extraction across GPUs. Once the features were extracted, training the classification head took 7.31 seconds. At 1,000× the data and assuming the same rate, this would take 7,310 seconds (2 hours and 2 minutes). [Individual workflow, Section 6](../dst-sprint-2/individual-workflows/Owen/SatMAE.ipynb)

I believe adapting SatMAE to classify EuroSAT in this way is a practical approach, particularly if the same collection will be used to train or update classifiers more than once. The feature extraction can be run in batches on GPUs and the cached features make subsequent classifier training cheap. A local planning authority or environmental agency could use a pipeline like this to label satellite tiles as forest, cropland or residential areas, then compare those labels across dates to flag changes in land use and monitor environmental impact over time.

The next step would be to test the model on images from regions and dates that were not used training. This would tell us how well the accuracy we saw on EuroSAT carries over to the places and conditions where the model would actually be used.