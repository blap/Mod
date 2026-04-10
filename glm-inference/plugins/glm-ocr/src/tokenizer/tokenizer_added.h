#ifndef TOKENIZER_ADDED_H
#define TOKENIZER_ADDED_H

#define NUM_ADDED 36

typedef struct { uint32_t id; const char* content; int special; } AddedToken;

static const AddedToken ADDED[] = {
  {59246, "<|endoftext|>", 1},
  {59247, "[MASK]", 1},
  {59248, "[gMASK]", 1},
  {59249, "[sMASK]", 1},
  {59250, "<sop>", 1},
  {59251, "<eop>", 1},
  {59252, "<|system|>", 1},
  {59253, "<|user|>", 1},
  {59254, "<|assistant|>", 1},
  {59255, "<|observation|>", 1},
  {59256, "<|begin_of_image|>", 1},
  {59257, "<|end_of_image|>", 1},
  {59258, "<|begin_of_video|>", 0},
  {59259, "<|end_of_video|>", 1},
  {59260, "<|begin_of_audio|>", 1},
  {59261, "<|end_of_audio|>", 1},
  {59262, "<|begin_of_transcription|>", 1},
  {59263, "<|end_of_transcription|>", 1},
  {59264, "<|code_prefix|>", 1},
  {59265, "<|code_middle|>", 1},
  {59266, "<|code_suffix|>", 1},
  {59267, "<think>", 0},
  {59268, "</think>", 0},
  {59269, "<tool_call>", 0},
  {59270, "</tool_call>", 0},
  {59271, "<tool_response>", 0},
  {59272, "</tool_response>", 0},
  {59273, "<arg_key>", 0},
  {59274, "</arg_key>", 0},
  {59275, "<arg_value>", 0},
  {59276, "</arg_value>", 0},
  {59277, "/nothink", 1},
  {59278, "<|begin_of_box|>", 0},
  {59279, "<|end_of_box|>", 0},
  {59280, "<|image|>", 0},
  {59281, "<|video|>", 0},
};

#endif
