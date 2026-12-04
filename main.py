from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_4bit=True)
model = AutoModelForCausalLM.from_pretrained("D:\\ML models\\Hf-models\\Qwen3-4B-Instruct-2507", device_map="auto", quantization_config=quantization_config)   

tokenizer = AutoTokenizer.from_pretrained("D:\\ML models\\Hf-models\\Qwen3-4B-Instruct-2507", padding_side="left")
model_inputs = tokenizer(["A list of colors: red, blue"], return_tensors="pt").to(model.device)

generated_ids = model.generate(**model_inputs)
tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
#"A list of colors: red, blue, green, yellow, orange, purple, pink,"

