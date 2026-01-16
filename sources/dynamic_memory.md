# Dynamic Memory in C

## Introduction

Dynamic memory allocation allows programs to request memory at runtime, enabling flexible data structures whose size isn't known at compile time. C provides four main functions for dynamic memory management: `malloc()`, `calloc()`, `realloc()`, and `free()`.

## Key Functions

### malloc() - Memory Allocation
```c
void* malloc(size_t size);
```
Allocates `size` bytes of uninitialized memory and returns a pointer to it.

### calloc() - Contiguous Allocation
```c
void* calloc(size_t num, size_t size);
```
Allocates memory for an array of `num` elements of `size` bytes each, initialized to zero.

### realloc() - Reallocation
```c
void* realloc(void* ptr, size_t new_size);
```
Resizes previously allocated memory block.

### free() - Deallocation
```c
void free(void* ptr);
```
Releases memory back to the system.

## Use Cases

### 1. Variable-Size Arrays
```c
#include <stdio.h>
#include <stdlib.h>

int main() {
    int n;
    printf("Enter number of elements: ");
    scanf("%d", &n);
    
    // Allocate array of size n
    int *arr = (int*)malloc(n * sizeof(int));
    
    if (arr == NULL) {
        printf("Memory allocation failed\n");
        return 1;
    }
    
    // Use the array
    for (int i = 0; i < n; i++) {
        arr[i] = i * 2;
        printf("%d ", arr[i]);
    }
    
    free(arr);  // Always free allocated memory
    return 0;
}
```

### 2. Dynamic Strings
```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char* create_greeting(const char* name) {
    // Allocate memory for "Hello, " + name + "!" + null terminator
    size_t len = strlen("Hello, ") + strlen(name) + 2;
    char* greeting = (char*)malloc(len);
    
    if (greeting == NULL) {
        return NULL;
    }
    
    sprintf(greeting, "Hello, %s!", name);
    return greeting;
}

int main() {
    char* msg = create_greeting("Alice");
    if (msg != NULL) {
        printf("%s\n", msg);
        free(msg);  // Caller responsible for freeing
    }
    return 0;
}
```

### 3. Dynamic 2D Arrays
```c
#include <stdio.h>
#include <stdlib.h>

int** create_matrix(int rows, int cols) {
    // Allocate array of row pointers
    int** matrix = (int**)malloc(rows * sizeof(int*));
    if (matrix == NULL) return NULL;
    
    // Allocate each row
    for (int i = 0; i < rows; i++) {
        matrix[i] = (int*)malloc(cols * sizeof(int));
        if (matrix[i] == NULL) {
            // Free previously allocated rows on failure
            for (int j = 0; j < i; j++) {
                free(matrix[j]);
            }
            free(matrix);
            return NULL;
        }
    }
    return matrix;
}

void free_matrix(int** matrix, int rows) {
    for (int i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

int main() {
    int rows = 3, cols = 4;
    int** matrix = create_matrix(rows, cols);
    
    if (matrix != NULL) {
        // Initialize and use matrix
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                matrix[i][j] = i * cols + j;
                printf("%2d ", matrix[i][j]);
            }
            printf("\n");
        }
        
        free_matrix(matrix, rows);
    }
    return 0;
}
```

### 4. Resizing with realloc()
```c
#include <stdio.h>
#include <stdlib.h>

int main() {
    int capacity = 2;
    int size = 0;
    int* arr = (int*)malloc(capacity * sizeof(int));
    
    if (arr == NULL) return 1;
    
    // Add elements, resizing when needed
    for (int i = 0; i < 10; i++) {
        if (size >= capacity) {
            capacity *= 2;
            int* temp = (int*)realloc(arr, capacity * sizeof(int));
            if (temp == NULL) {
                free(arr);
                return 1;
            }
            arr = temp;
            printf("Resized to capacity: %d\n", capacity);
        }
        arr[size++] = i;
    }
    
    printf("Final array: ");
    for (int i = 0; i < size; i++) {
        printf("%d ", arr[i]);
    }
    printf("\n");
    
    free(arr);
    return 0;
}
```

## Best Practices

1. **Always check for NULL** - Memory allocation can fail
2. **Free what you allocate** - Every `malloc`/`calloc` needs a corresponding `free`
3. **Don't use after free** - Accessing freed memory is undefined behavior
4. **Avoid double free** - Freeing the same pointer twice causes crashes
5. **Set pointers to NULL after free** - Helps prevent use-after-free bugs
6. **Match allocation/deallocation** - Use `free()` for `malloc()`/`calloc()`/`realloc()`

## Common Pitfalls

```c
// DON'T: Forget to check for NULL
int* arr = (int*)malloc(100 * sizeof(int));
arr[0] = 5;  // May crash if malloc failed

// DO: Always check
int* arr = (int*)malloc(100 * sizeof(int));
if (arr == NULL) {
    // Handle error
    return 1;
}
arr[0] = 5;  // Safe

// DON'T: Lose the pointer before freeing
int* arr = (int*)malloc(100 * sizeof(int));
arr = NULL;  // Memory leak! Lost reference to allocated memory

// DON'T: Use after free
int* arr = (int*)malloc(100 * sizeof(int));
free(arr);
arr[0] = 5;  // Undefined behavior!
```

## Summary

Dynamic memory allocation is essential for creating flexible programs in C. Key points:
- Use `malloc()` for general allocation, `calloc()` for zero-initialized arrays
- Always check if allocation succeeded (NULL check)
- Free allocated memory when done to prevent memory leaks
- Use `realloc()` to resize existing allocations efficiently
