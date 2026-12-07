CXX ?= g++
CXXFLAGS ?= -std=c++17 -g -Wall -Wextra -Wpedantic

.PHONY: all
all: gpu

gpu: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm gpu