# PyTorch 2.x Projects Collection (1–135)

Full **PyTorch 2.x** implementations of **135** AI & deep learning projects — from foundational autograd and CNNs through modern LLMs, RAG, LoRA/QLoRA, DPO, MoE, Diffusion, Flow Matching, SAM, VLMs, Whisper, GCN, Mamba/SSM, KV Cache, Agents, Quantization/ONNX, AMP/`torch.compile`, and **frontier topics (GRPO, Test-Time Compute/PRM, MLA, BitNet b1.58, FP8, Gated DeltaNet, MDLM, DiT/adaLN-Zero, ColPali Visual RAG, GraphRAG, MCP Multi-Agent, Medusa/MTP, VLA Robotics, Gaussian Splatting, and RVQ Speech-to-Speech)**. All notebooks are kept simple (no lifecycle wrappers, no modernization notes, and saved outputs cleared). Projects **121–135** include line-by-line comments and beginner-friendly markdown.

## Recommended Install
```bash
pip install torch torchvision torchaudio transformers diffusers peft trl accelerate bitsandbytes sentence-transformers faiss-cpu rank-bm25 ultralytics scikit-learn matplotlib pillow opencv-python onnx onnxruntime
```
*(Install only the packages needed for the specific notebook you run.)*

## Complete PyTorch Index (1–135)

| # | Notebook | Topic |
|---:|---|---|
| 1 | [project_1_linear_regression.ipynb](./project_1_linear_regression.ipynb) | Linear Regression with PyTorch |
| 2 | [project_2_logistic_regression.ipynb](./project_2_logistic_regression.ipynb) | Logistic Regression Classifier with PyTorch |
| 3 | [project_3_multi_layer_perceptron.ipynb](./project_3_multi_layer_perceptron.ipynb) | Multilayer Perceptron (MLP) on Iris |
| 4 | [project_4_gradient_tape.ipynb](./project_4_gradient_tape.ipynb) | Manual Autograd Training Loop (GradientTape Equivalent) |
| 5 | [project_5_custom_loss_and_metrics.ipynb](./project_5_custom_loss_and_metrics.ipynb) | Custom Loss Function and Metrics (Huber + R²) |
| 6 | [project_6_batch_normalization_demo.ipynb](./project_6_batch_normalization_demo.ipynb) | Batch Normalization Demo in PyTorch |
| 7 | [project_7_learning_rate_scheduling.ipynb](./project_7_learning_rate_scheduling.ipynb) | Learning Rate Scheduling with CosineAnnealingLR |
| 8 | [project_8_early_stopping_and_checkpointing.ipynb](./project_8_early_stopping_and_checkpointing.ipynb) | Early Stopping & Safe Model Checkpointing |
| 9 | [project_9_binary_classification_tabular.ipynb](./project_9_binary_classification_tabular.ipynb) | Binary Classification on Tabular Data |
| 10 | [project_10_fashion_mnist.ipynb](./project_10_fashion_mnist.ipynb) | Multi-Class Classification on Fashion-MNIST |
| 11 | [project_11_image_normalization_pipeline.ipynb](./project_11_image_normalization_pipeline.ipynb) | Image Normalization Pipeline (torchvision.transforms.v2) |
| 12 | [project_12_train_val_test_split.ipynb](./project_12_train_val_test_split.ipynb) | Train/Validation/Test Split Utility (PyTorch random_split) |
| 13 | [project_13_tensorboard_logging.ipynb](./project_13_tensorboard_logging.ipynb) | TensorBoard Logging Visualizer with SummaryWriter |
| 14 | [project_14_tfds_loader.ipynb](./project_14_tfds_loader.ipynb) | Dataset & DataLoader Optimization (CIFAR-10) |
| 15 | [project_15_tf_hub_pretrained_model.ipynb](./project_15_tf_hub_pretrained_model.ipynb) | Pretrained MobileNetV2 Classification (torchvision) |
| 16 | [project_16_cnn_mnist.ipynb](./project_16_cnn_mnist.ipynb) | CNN for Handwritten Digit Recognition (MNIST) |
| 17 | [project_17_image_augmentation.ipynb](./project_17_image_augmentation.ipynb) | Image Augmentation with torchvision.transforms.v2 |
| 18 | [project_18_cifar10_classification.ipynb](./project_18_cifar10_classification.ipynb) | CIFAR-10 Image Classification with Residual CNN |
| 19 | [project_19_face_mask_detection_cnn.ipynb](./project_19_face_mask_detection_cnn.ipynb) | Custom CNN for Face Mask Detection (PyTorch) |
| 20 | [project_20_transfer_learning_mobilenet.ipynb](./project_20_transfer_learning_mobilenet.ipynb) | Transfer Learning with MobileNetV2 (torchvision) |
| 21 | [project_21_finetune_inceptionv3.ipynb](./project_21_finetune_inceptionv3.ipynb) | Fine-Tune InceptionV3 / ConvNeXt Backbone (PyTorch) |
| 22 | [project_22_object_detection_ssd.ipynb](./project_22_object_detection_ssd.ipynb) | Object Detection with YOLO11 (PyTorch Backend) |
| 23 | [project_23_realtime_object_detection_webcam.ipynb](./project_23_realtime_object_detection_webcam.ipynb) | Real-Time Webcam Object Detection (YOLO11 + PyTorch) |
| 24 | [project_24_semantic_segmentation_deeplabv3.ipynb](./project_24_semantic_segmentation_deeplabv3.ipynb) | Semantic Segmentation with SegFormer (PyTorch) |
| 25 | [project_25_ocr_cnn_ctc.ipynb](./project_25_ocr_cnn_ctc.ipynb) | OCR with CRNN (CNN + BiGRU + CTC Loss) |
| 26 | [project_26_image_colorization_unet.ipynb](./project_26_image_colorization_unet.ipynb) | Image Colorization with U-Net (PyTorch) |
| 27 | [project_27_style_transfer.ipynb](./project_27_style_transfer.ipynb) | Neural Style Transfer with VGG19 (PyTorch) |
| 28 | [project_28_super_resolution_edsr.ipynb](./project_28_super_resolution_edsr.ipynb) | Image Super-Resolution with Swin2SR (PyTorch) |
| 29 | [project_29_image_denoising_autoencoder.ipynb](./project_29_image_denoising_autoencoder.ipynb) | Image Denoising Autoencoder (PyTorch) |
| 30 | [project_30_monocular_depth_estimation.ipynb](./project_30_monocular_depth_estimation.ipynb) | Monocular Depth Estimation with Depth Anything V2 |
| 31 | [project_31_imdb_text_classification.ipynb](./project_31_imdb_text_classification.ipynb) | Text Classification with Embedding + Mean Pooling (PyTorch) |
| 32 | [project_32_subword_tokenization.ipynb](./project_32_subword_tokenization.ipynb) | Subword BPE Tokenization (Hugging Face Tokenizers) |
| 33 | [project_33_bilstm_sentiment_analysis.ipynb](./project_33_bilstm_sentiment_analysis.ipynb) | Bidirectional LSTM Sentiment Analysis (PyTorch) |
| 34 | [project_34_word2vec_custom_training.ipynb](./project_34_word2vec_custom_training.ipynb) | Word2Vec Skip-Gram with Negative Sampling (PyTorch) |
| 35 | [project_35_seq2seq_translator.ipynb](./project_35_seq2seq_translator.ipynb) | Seq2Seq Translator with Encoder-Decoder GRU (PyTorch) |
| 36 | [project_36_gru_language_model.ipynb](./project_36_gru_language_model.ipynb) | Character-Level GRU Language Model (PyTorch) |
| 37 | [project_37_ner_bilstm.ipynb](./project_37_ner_bilstm.ipynb) | Named Entity Recognition with BiLSTM (PyTorch) |
| 38 | [project_38_attention_mechanism.ipynb](./project_38_attention_mechanism.ipynb) | Scaled Dot-Product Attention Mechanism (PyTorch) |
| 39 | [project_39_transformer_encoder.ipynb](./project_39_transformer_encoder.ipynb) | Transformer Encoder for Text Embeddings (PyTorch) |
| 40 | [project_40_text_summarization_pegasus.ipynb](./project_40_text_summarization_pegasus.ipynb) | Text Summarization with BART (PyTorch + Transformers) |
| 41 | [project_41_chatbot_seq2seq_attention.ipynb](./project_41_chatbot_seq2seq_attention.ipynb) | Chatbot using Seq2Seq + Bahdanau Attention (PyTorch) |
| 42 | [project_42_question_answering_bert.ipynb](./project_42_question_answering_bert.ipynb) | Extractive Question Answering with RoBERTa-SQuAD2 (PyTorch) |
| 43 | [project_43_fake_news_detection_tfidf_dnn.ipynb](./project_43_fake_news_detection_tfidf_dnn.ipynb) | Fake News Detection (TF-IDF + PyTorch MLP) |
| 44 | [project_44_topic_modeling_lda_tfp.ipynb](./project_44_topic_modeling_lda_tfp.ipynb) | Topic Modeling with Dirichlet Sampling (PyTorch Distributions) |
| 45 | [project_45_spelling_correction_model.ipynb](./project_45_spelling_correction_model.ipynb) | Spelling Correction Model (Seq2Seq / Edit Distance) |
| 46 | [project_46_temperature_forecasting_lstm.ipynb](./project_46_temperature_forecasting_lstm.ipynb) | Temperature Forecasting with LSTM (PyTorch) |
| 47 | [project_47_stock_price_prediction_rnn.ipynb](./project_47_stock_price_prediction_rnn.ipynb) | Stock Price Prediction using Simple RNN (PyTorch) |
| 48 | [project_48_multivariate_time_series_lstm.ipynb](./project_48_multivariate_time_series_lstm.ipynb) | Multivariate Time Series Forecasting (LSTM) |
| 49 | [project_49_time_series_anomaly_detection.ipynb](./project_49_time_series_anomaly_detection.ipynb) | Time Series Anomaly Detection (Autoencoder) |
| 50 | [project_50_sequence_prediction_conv1d.ipynb](./project_50_sequence_prediction_conv1d.ipynb) | Sequence Prediction with Conv1d (PyTorch) |
| 51 | [project_51_traffic_flow_forecasting.ipynb](./project_51_traffic_flow_forecasting.ipynb) | Traffic Flow Forecasting with GRU (PyTorch) |
| 52 | [project_52_weather_forecasting_ensemble.ipynb](./project_52_weather_forecasting_ensemble.ipynb) | Weather Forecasting Ensemble (LSTM + GRU + MLP) |
| 53 | [project_53_air_quality_prediction_lstm.ipynb](./project_53_air_quality_prediction_lstm.ipynb) | Air Quality Prediction with LSTM (PyTorch) |
| 54 | [project_54_speech_emotion_recognition_mfcc_dnn.ipynb](./project_54_speech_emotion_recognition_mfcc_dnn.ipynb) | Speech Emotion Recognition (torchaudio MFCC + MLP) |
| 55 | [project_55_realtime_emotion_recognition.ipynb](./project_55_realtime_emotion_recognition.ipynb) | Real-Time Audio Emotion Recognition Pipeline (PyTorch) |
| 56 | [project_56_speaker_identification_mfcc_lstm.ipynb](./project_56_speaker_identification_mfcc_lstm.ipynb) | Speaker Identification (MFCC + LSTM in PyTorch) |
| 57 | [project_57_music_genre_classification_cnn.ipynb](./project_57_music_genre_classification_cnn.ipynb) | Music Genre Classification (MelSpectrogram + 2D CNN) |
| 58 | [project_58_audio_scene_classification_urbansound8k.ipynb](./project_58_audio_scene_classification_urbansound8k.ipynb) | Audio Scene Classification (UrbanSound8K-style CNN) |
| 59 | [project_59_speech_command_recognition_cnn.ipynb](./project_59_speech_command_recognition_cnn.ipynb) | Speech Command Recognition (CNN + SpecAugment) |
| 60 | [project_60_emotion_classification_bert.ipynb](./project_60_emotion_classification_bert.ipynb) | Emotion Classification with DistilRoBERTa (PyTorch) |
| 61 | [project_61_question_generation_t5.ipynb](./project_61_question_generation_t5.ipynb) | Question Generation with FLAN-T5 (PyTorch) |
| 62 | [project_62_text_summarization_t5.ipynb](./project_62_text_summarization_t5.ipynb) | Automatic Text Summarization with FLAN-T5 (PyTorch) |
| 63 | [project_63_paraphrase_generation_t5.ipynb](./project_63_paraphrase_generation_t5.ipynb) | Paraphrase Generation with FLAN-T5 (PyTorch) |
| 64 | [project_64_grammar_correction_t5.ipynb](./project_64_grammar_correction_t5.ipynb) | Grammar Correction with FLAN-T5 (PyTorch) |
| 65 | [project_65_text_simplification_t5.ipynb](./project_65_text_simplification_t5.ipynb) | Text Simplification with FLAN-T5 (PyTorch) |
| 66 | [project_66_retrieval_augmented_generation_intro.ipynb](./project_66_retrieval_augmented_generation_intro.ipynb) | Retrieval-Augmented Generation (RAG) Introduction (PyTorch) |
| 67 | [project_67_dialogue_generation_dialogpt.ipynb](./project_67_dialogue_generation_dialogpt.ipynb) | Multi-Turn Dialogue Generation with Qwen2.5-Instruct |
| 68 | [project_68_intent_classification_bert.ipynb](./project_68_intent_classification_bert.ipynb) | Intent Classification with Fine-Tuned BERT (PyTorch) |
| 69 | [project_69_zero_shot_classification_bart_nli.ipynb](./project_69_zero_shot_classification_bart_nli.ipynb) | Zero-Shot Classification with BART-MNLI (PyTorch) |
| 70 | [project_70_few_shot_classification_gpt_prompting.ipynb](./project_70_few_shot_classification_gpt_prompting.ipynb) | Few-Shot Classification with Qwen2.5 Prompting (PyTorch) |
| 71 | [project_71_text_embeddings_sentence_transformers.ipynb](./project_71_text_embeddings_sentence_transformers.ipynb) | Text Embeddings with BGE Sentence Transformers (PyTorch) |
| 72 | [project_72_semantic_search_sentence_embeddings.ipynb](./project_72_semantic_search_sentence_embeddings.ipynb) | Semantic Search with Dense Embeddings (PyTorch) |
| 73 | [project_73_faq_matching_system.ipynb](./project_73_faq_matching_system.ipynb) | FAQ Matching System (PyTorch + BGE Embeddings) |
| 74 | [project_74_multilingual_text_similarity_labse.ipynb](./project_74_multilingual_text_similarity_labse.ipynb) | Multilingual Text Similarity with BGE-M3 (PyTorch) |
| 75 | [project_75_language_detection_transformer_embeddings.ipynb](./project_75_language_detection_transformer_embeddings.ipynb) | Language Detection with Multilingual Embeddings (PyTorch) |
| 76 | [project_76_ner_spacy_bert.ipynb](./project_76_ner_spacy_bert.ipynb) | Named Entity Recognition with BERT (PyTorch) |
| 77 | [project_77_coreference_resolution_spacy.ipynb](./project_77_coreference_resolution_spacy.ipynb) | Coreference / Pronoun Resolution (PyTorch Transformer Scoring) |
| 78 | [project_78_relation_extraction_spacy_matcher.ipynb](./project_78_relation_extraction_spacy_matcher.ipynb) | Relation Extraction with Zero-Shot NLI / Transformers (PyTorch) |
| 79 | [project_79_document_classification_tfidf_svm.ipynb](./project_79_document_classification_tfidf_svm.ipynb) | Document Classification (TF-IDF + Linear PyTorch SVM) |
| 80 | [project_80_spam_detection_naive_bayes.ipynb](./project_80_spam_detection_naive_bayes.ipynb) | Spam Detection (Multinomial Naive Bayes in PyTorch) |
| 81 | [project_81_news_topic_classification_distilbert.ipynb](./project_81_news_topic_classification_distilbert.ipynb) | News Topic Classification with DistilBERT (PyTorch) |
| 82 | [project_82_multilabel_text_classification_sigmoid.ipynb](./project_82_multilabel_text_classification_sigmoid.ipynb) | Multi-Label Text Classification with BCEWithLogitsLoss (PyTorch) |
| 83 | [project_83_custom_text_classifier_hf_trainer.ipynb](./project_83_custom_text_classifier_hf_trainer.ipynb) | Custom Text Classifier with Modern Hugging Face Trainer (PyTorch) |
| 84 | [project_84_contrastive_learning_sentence_embeddings.ipynb](./project_84_contrastive_learning_sentence_embeddings.ipynb) | Contrastive Learning (InfoNCE / SimCSE Loss in PyTorch) |
| 85 | [project_85_text_to_sql_transformers.ipynb](./project_85_text_to_sql_transformers.ipynb) | Text-to-SQL with T5-LM-Large-Spider (PyTorch) |
| 86 | [project_86_table_to_text_t5.ipynb](./project_86_table_to_text_t5.ipynb) | Table-to-Text Generation with FLAN-T5 (PyTorch) |
| 87 | [project_87_text_to_image_prompt_generation.ipynb](./project_87_text_to_image_prompt_generation.ipynb) | Text-to-Image Prompt Enhancement with FLAN-T5 (PyTorch) |
| 88 | [project_88_image_to_text_clip.ipynb](./project_88_image_to_text_clip.ipynb) | Image-Text Matching with CLIP (PyTorch) |
| 89 | [project_89_object_detection_yolov5_transformers.ipynb](./project_89_object_detection_yolov5_transformers.ipynb) | Object Detection with YOLO11 (PyTorch) |
| 90 | [project_90_style_transfer_vgg19.ipynb](./project_90_style_transfer_vgg19.ipynb) | Style Transfer with Pretrained VGG19 (PyTorch) |
| 91 | [project_91_object_detection_hf_detr.ipynb](./project_91_object_detection_hf_detr.ipynb) | Real-Time Transformer Object Detection with RT-DETR (PyTorch) |
| 92 | [project_92_image_captioning_blip.ipynb](./project_92_image_captioning_blip.ipynb) | Image Captioning with BLIP (PyTorch) |
| 93 | [project_93_facial_recognition_opencv_dl.ipynb](./project_93_facial_recognition_opencv_dl.ipynb) | Facial Recognition with Metric Embedding Network (PyTorch) |
| 94 | [project_94_realtime_object_detection_opencv.ipynb](./project_94_realtime_object_detection_opencv.ipynb) | Real-Time Object Detection with OpenCV + TorchVision |
| 95 | [project_95_image_super_resolution_pretrained.ipynb](./project_95_image_super_resolution_pretrained.ipynb) | Pretrained 4× Image Super-Resolution (Swin2SR in PyTorch) |
| 96 | [project_96_image_to_image_translation_gans.ipynb](./project_96_image_to_image_translation_gans.ipynb) | Image-to-Image Translation GAN (Pix2Pix-Style PyTorch) |
| 97 | [project_97_video_frame_interpolation_dl.ipynb](./project_97_video_frame_interpolation_dl.ipynb) | Video Frame Interpolation Residual CNN (PyTorch) |
| 98 | [project_98_realtime_video_style_transfer.ipynb](./project_98_realtime_video_style_transfer.ipynb) | Real-Time Video Style Transfer Feed-Forward Net (PyTorch) |
| 99 | [project_99_image_captioning_transformers.ipynb](./project_99_image_captioning_transformers.ipynb) | Image Captioning with BLIP / Transformers (PyTorch) |
| 100 | [project_100_text_to_image_dalle.ipynb](./project_100_text_to_image_dalle.ipynb) | Text-to-Image Generation with SDXL-Turbo (PyTorch + Diffusers) |
| 101 | [project_101_vision_transformer_vit.ipynb](./project_101_vision_transformer_vit.ipynb) | Vision Transformer (ViT) from Scratch |
| 102 | [project_102_modern_transformer_rope_rms_swiglu.ipynb](./project_102_modern_transformer_rope_rms_swiglu.ipynb) | Modern LLM Block: RoPE, RMSNorm, SwiGLU & GQA |
| 103 | [project_103_lora_peft_finetuning.ipynb](./project_103_lora_peft_finetuning.ipynb) | Parameter-Efficient Fine-Tuning with LoRA (PEFT) |
| 104 | [project_104_qlora_4bit_llm_finetuning.ipynb](./project_104_qlora_4bit_llm_finetuning.ipynb) | Quantized 4-bit LLM Fine-Tuning (QLoRA) |
| 105 | [project_105_rag_vector_search_pipeline.ipynb](./project_105_rag_vector_search_pipeline.ipynb) | RAG Pipeline with Chunking & FAISS Vector Search |
| 106 | [project_106_hybrid_rag_reranking.ipynb](./project_106_hybrid_rag_reranking.ipynb) | Hybrid RAG: BM25 + Dense Retrieval & Cross-Encoder Reranking |
| 107 | [project_107_dpo_preference_alignment.ipynb](./project_107_dpo_preference_alignment.ipynb) | Direct Preference Optimization (DPO) for LLM Alignment |
| 108 | [project_108_mixture_of_experts_moe.ipynb](./project_108_mixture_of_experts_moe.ipynb) | Sparse Mixture-of-Experts (MoE) Layer from Scratch |
| 109 | [project_109_ddpm_diffusion_model.ipynb](./project_109_ddpm_diffusion_model.ipynb) | Denoising Diffusion Probabilistic Model (DDPM) from Scratch |
| 110 | [project_110_flow_matching_generative_model.ipynb](./project_110_flow_matching_generative_model.ipynb) | Conditional Flow Matching (Rectified Flow) |
| 111 | [project_111_stable_diffusion_sdxl_turbo.ipynb](./project_111_stable_diffusion_sdxl_turbo.ipynb) | Fast Text-to-Image & Img2Img with SDXL-Turbo |
| 112 | [project_112_segment_anything_sam.ipynb](./project_112_segment_anything_sam.ipynb) | Zero-Shot Promptable Segmentation with Segment Anything (SAM) |
| 113 | [project_113_multimodal_vlm_qwen_vl.ipynb](./project_113_multimodal_vlm_qwen_vl.ipynb) | Multimodal Vision-Language Model (Visual QA & OCR) |
| 114 | [project_114_whisper_speech_recognition.ipynb](./project_114_whisper_speech_recognition.ipynb) | Automatic Speech Recognition & Translation with Whisper |
| 115 | [project_115_graph_neural_network_gcn.ipynb](./project_115_graph_neural_network_gcn.ipynb) | Graph Neural Network (GCN) from Scratch in PyTorch |
| 116 | [project_116_state_space_model_mamba_intro.ipynb](./project_116_state_space_model_mamba_intro.ipynb) | Selective State Space Model (SSM / Mamba-Style Block) |
| 117 | [project_117_speculative_decoding_kv_cache.ipynb](./project_117_speculative_decoding_kv_cache.ipynb) | LLM Inference Optimization: KV Cache & Speculative Decoding |
| 118 | [project_118_tool_calling_agentic_workflow.ipynb](./project_118_tool_calling_agentic_workflow.ipynb) | Tool-Calling AI Agent Workflow (ReAct Loop) |
| 119 | [project_119_quantization_onnx_export.ipynb](./project_119_quantization_onnx_export.ipynb) | Dynamic INT8 Quantization & ONNX Export for Deployment |
| 120 | [project_120_mixed_precision_profiling_compile.ipynb](./project_120_mixed_precision_profiling_compile.ipynb) | Mixed Precision (AMP), Gradient Checkpointing & torch.compile |
| 121 | [project_121_grpo_reasoning_rl.ipynb](./project_121_grpo_reasoning_rl.ipynb) | GRPO (Group Relative Policy Optimization) for Reasoning Models (PyTorch 2.x) |
| 122 | [project_122_test_time_compute_scaling.ipynb](./project_122_test_time_compute_scaling.ipynb) | Test-Time Compute Scaling: Best-of-N & Process Reward Verifier (PyTorch 2.x) |
| 123 | [project_123_multi_head_latent_attention_mla.ipynb](./project_123_multi_head_latent_attention_mla.ipynb) | Multi-Head Latent Attention (MLA) for KV-Cache Compression (PyTorch 2.x) |
| 124 | [project_124_bitnet_158bit_ternary_quantization.ipynb](./project_124_bitnet_158bit_ternary_quantization.ipynb) | BitNet b1.58: Ternary 1.58-bit Weights with STE (PyTorch 2.x) |
| 125 | [project_125_fp8_dynamic_quantization.ipynb](./project_125_fp8_dynamic_quantization.ipynb) | FP8 Dynamic Scaling & Low-Precision Training Simulation (PyTorch 2.x) |
| 126 | [project_126_linear_attention_gated_deltanet.ipynb](./project_126_linear_attention_gated_deltanet.ipynb) | Linear Attention & Gated DeltaNet (Sub-Quadratic Sequence Model) (PyTorch 2.x) |
| 127 | [project_127_masked_diffusion_llm.ipynb](./project_127_masked_diffusion_llm.ipynb) | Masked Diffusion Language Model (MDLM / Discrete Diffusion) (PyTorch 2.x) |
| 128 | [project_128_dit_diffusion_transformer.ipynb](./project_128_dit_diffusion_transformer.ipynb) | Diffusion Transformer (DiT) with adaLN-Zero Conditioning (PyTorch 2.x) |
| 129 | [project_129_visual_rag_colpali.ipynb](./project_129_visual_rag_colpali.ipynb) | Visual Document RAG (ColPali-Style Late Interaction MaxSim) (PyTorch 2.x) |
| 130 | [project_130_graphrag_knowledge_graph.ipynb](./project_130_graphrag_knowledge_graph.ipynb) | GraphRAG: Entity Graph, Community Detection & Hybrid Retrieval (PyTorch 2.x) |
| 131 | [project_131_mcp_tool_server_agent.ipynb](./project_131_mcp_tool_server_agent.ipynb) | MCP-Style Tool Server & Structured Multi-Agent Orchestrator (PyTorch 2.x) |
| 132 | [project_132_medusa_multi_token_prediction.ipynb](./project_132_medusa_multi_token_prediction.ipynb) | Multi-Token Prediction (MTP) & Medusa Draft Heads (PyTorch 2.x) |
| 133 | [project_133_vision_language_action_vla.ipynb](./project_133_vision_language_action_vla.ipynb) | Vision-Language-Action (VLA) Policy for Physical AI (PyTorch 2.x) |
| 134 | [project_134_3d_gaussian_splatting_intro.ipynb](./project_134_3d_gaussian_splatting_intro.ipynb) | Differentiable Gaussian Splatting (Toy Rasterizer) (PyTorch 2.x) |
| 135 | [project_135_multimodal_speech_to_speech.ipynb](./project_135_multimodal_speech_to_speech.ipynb) | Speech-to-Speech Codec Tokens & Residual Vector Quantization (RVQ) (PyTorch 2.x) |
