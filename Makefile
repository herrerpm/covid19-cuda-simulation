NVCC ?= nvcc
NVCC_FLAGS ?= -O2
TARGET := build/covid_simulation
SRC := src/covid_simulation.cu

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build
