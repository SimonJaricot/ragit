# Memory Leaks in C

## Introduction

A **memory leak** occurs when dynamically allocated memory is no longer accessible but hasn't been freed, causing the program to consume increasing amounts of memory over time. In long-running programs, memory leaks can lead to performance degradation or crashes.

## What Causes Memory Leaks?

### 1. Forgetting to Free Memory
```c
#include <stdlib.h>

void leak_example() {
    int* ptr = (int*)malloc(100 * sizeof(int));
    // Use ptr...
    // Function returns without free(ptr)
}  // Memory is leaked!
```

### 2. Losing Pointer Reference
```c
#include <stdlib.h>

void leak_example() {
    int* ptr = (int*)malloc(100 * sizeof(int));
    ptr = NULL;  // Lost reference - can't free it now!
}  // Memory is leaked!
```

### 3. Reassigning Without Freeing
```c
#include <stdlib.h>

void leak_example() {
    int* ptr = (int*)malloc(100 * sizeof(int));
    ptr = (int*)malloc(200 * sizeof(int));  // Lost first allocation!
}  // First 100 ints are leaked!
```

### 4. Early Return Without Cleanup
```c
#include <stdlib.h>
#include <stdio.h>

int leak_example(int n) {
    int* arr = (int*)malloc(n * sizeof(int));
    if (arr == NULL) return -1;
    
    if (n < 0) {
        return -1;  // Forgot to free arr!
    }
    
    // Use arr...
    free(arr);
    return 0;
}
```

## Common Leak Patterns and Fixes

### Pattern 1: Simple Leak
```c
// WRONG: Memory leak
void bad_function() {
    char* str = (char*)malloc(100);
    if (str == NULL) return;
    
    strcpy(str, "Hello, World!");
    printf("%s\n", str);
    // Missing free(str)!
}

// CORRECT: Proper cleanup
void good_function() {
    char* str = (char*)malloc(100);
    if (str == NULL) return;
    
    strcpy(str, "Hello, World!");
    printf("%s\n", str);
    free(str);  // Always free
}
```

### Pattern 2: Multiple Exit Points
```c
#include <stdlib.h>
#include <stdio.h>

// WRONG: Leak on error path
int bad_process_file(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) return -1;
    
    char* buffer = (char*)malloc(1024);
    if (buffer == NULL) {
        fclose(file);
        return -1;
    }
    
    if (fread(buffer, 1, 1024, file) == 0) {
        return -1;  // Leak: forgot to free buffer and close file!
    }
    
    printf("%s\n", buffer);
    
    free(buffer);
    fclose(file);
    return 0;
}

// CORRECT: Cleanup on all paths
int good_process_file(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) return -1;
    
    char* buffer = (char*)malloc(1024);
    if (buffer == NULL) {
        fclose(file);
        return -1;
    }
    
    int result = 0;
    if (fread(buffer, 1, 1024, file) == 0) {
        result = -1;  // Set error but don't return yet
    } else {
        printf("%s\n", buffer);
    }
    
    // Single cleanup point
    free(buffer);
    fclose(file);
    return result;
}
```

### Pattern 3: Linked List Leaks
```c
#include <stdlib.h>
#include <stdio.h>

typedef struct Node {
    int data;
    struct Node* next;
} Node;

// WRONG: Only frees first node
void bad_free_list(Node* head) {
    free(head);  // Other nodes are leaked!
}

// CORRECT: Free all nodes
void good_free_list(Node* head) {
    Node* current = head;
    while (current != NULL) {
        Node* next = current->next;
        free(current);
        current = next;
    }
}

// Create a list for testing
Node* create_list(int n) {
    Node* head = NULL;
    Node* tail = NULL;
    
    for (int i = 0; i < n; i++) {
        Node* new_node = (Node*)malloc(sizeof(Node));
        if (new_node == NULL) {
            good_free_list(head);
            return NULL;
        }
        
        new_node->data = i;
        new_node->next = NULL;
        
        if (head == NULL) {
            head = new_node;
            tail = new_node;
        } else {
            tail->next = new_node;
            tail = new_node;
        }
    }
    return head;
}
```

### Pattern 4: Reallocation Leaks
```c
#include <stdlib.h>
#include <stdio.h>

// WRONG: Leak if realloc fails
void bad_resize() {
    int* arr = (int*)malloc(10 * sizeof(int));
    if (arr == NULL) return;
    
    arr = (int*)realloc(arr, 20 * sizeof(int));  // If fails, original memory leaked!
    if (arr == NULL) return;
    
    free(arr);
}

// CORRECT: Keep reference to original
void good_resize() {
    int* arr = (int*)malloc(10 * sizeof(int));
    if (arr == NULL) return;
    
    int* temp = (int*)realloc(arr, 20 * sizeof(int));
    if (temp == NULL) {
        free(arr);  // Free original on failure
        return;
    }
    arr = temp;  // Update only on success
    
    free(arr);
}
```

## Detecting Memory Leaks

### Method 1: Manual Tracking
```c
#include <stdio.h>
#include <stdlib.h>

static int allocation_count = 0;

void* tracked_malloc(size_t size) {
    void* ptr = malloc(size);
    if (ptr != NULL) {
        allocation_count++;
        printf("Allocated: %p (count: %d)\n", ptr, allocation_count);
    }
    return ptr;
}

void tracked_free(void* ptr) {
    if (ptr != NULL) {
        allocation_count--;
        printf("Freed: %p (count: %d)\n", ptr, allocation_count);
        free(ptr);
    }
}

int main() {
    int* a = (int*)tracked_malloc(sizeof(int));
    int* b = (int*)tracked_malloc(sizeof(int));
    
    tracked_free(a);
    tracked_free(b);
    
    printf("Final allocation count: %d\n", allocation_count);
    if (allocation_count != 0) {
        printf("WARNING: Memory leak detected!\n");
    }
    
    return 0;
}
```

### Method 2: Valgrind (Linux/Mac)
```bash
# Compile with debug symbols
gcc -g -o program program.c

# Run with Valgrind
valgrind --leak-check=full --show-leak-kinds=all ./program

# Example output:
# ==12345== LEAK SUMMARY:
# ==12345==    definitely lost: 400 bytes in 1 blocks
# ==12345==    indirectly lost: 0 bytes in 0 blocks
```

### Example Program with Leak
```c
#include <stdlib.h>
#include <string.h>

int main() {
    // Intentional leak for demonstration
    char* str1 = (char*)malloc(100);
    strcpy(str1, "This will be freed");
    
    char* str2 = (char*)malloc(100);
    strcpy(str2, "This will leak!");
    
    free(str1);
    // str2 not freed - Valgrind will detect this!
    
    return 0;
}
```

## Real-World Example: Dynamic Array
```c
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int* data;
    size_t size;
    size_t capacity;
} DynamicArray;

// Initialize array
DynamicArray* array_create(size_t initial_capacity) {
    DynamicArray* arr = (DynamicArray*)malloc(sizeof(DynamicArray));
    if (arr == NULL) return NULL;
    
    arr->data = (int*)malloc(initial_capacity * sizeof(int));
    if (arr->data == NULL) {
        free(arr);  // Don't leak the struct!
        return NULL;
    }
    
    arr->size = 0;
    arr->capacity = initial_capacity;
    return arr;
}

// Add element
int array_push(DynamicArray* arr, int value) {
    if (arr == NULL) return -1;
    
    if (arr->size >= arr->capacity) {
        size_t new_capacity = arr->capacity * 2;
        int* new_data = (int*)realloc(arr->data, new_capacity * sizeof(int));
        if (new_data == NULL) {
            return -1;  // Original data still valid
        }
        arr->data = new_data;
        arr->capacity = new_capacity;
    }
    
    arr->data[arr->size++] = value;
    return 0;
}

// IMPORTANT: Must free both the data and the struct
void array_destroy(DynamicArray* arr) {
    if (arr != NULL) {
        free(arr->data);  // Free the array first
        free(arr);        // Then free the struct
    }
}

int main() {
    DynamicArray* arr = array_create(4);
    if (arr == NULL) return 1;
    
    for (int i = 0; i < 10; i++) {
        array_push(arr, i * 10);
    }
    
    printf("Array contents: ");
    for (size_t i = 0; i < arr->size; i++) {
        printf("%d ", arr->data[i]);
    }
    printf("\n");
    
    array_destroy(arr);  // Proper cleanup
    return 0;
}
```

## Prevention Strategies

### 1. RAII Pattern (Resource Acquisition Is Initialization)
```c
void process_data() {
    char* buffer = (char*)malloc(1024);
    if (buffer == NULL) return;
    
    // Use goto for cleanup (common C pattern)
    if (some_error_condition) {
        goto cleanup;
    }
    
    // More processing...
    
cleanup:
    free(buffer);
}
```

### 2. Set Pointers to NULL After Free
```c
void safe_pattern() {
    int* ptr = (int*)malloc(sizeof(int));
    if (ptr == NULL) return;
    
    *ptr = 42;
    
    free(ptr);
    ptr = NULL;  // Prevents use-after-free bugs
    
    // Later code won't crash if it checks for NULL
    if (ptr != NULL) {
        *ptr = 100;  // Won't execute
    }
}
```

### 3. Ownership Documentation
```c
// Caller owns returned memory and must free it
char* create_string(const char* text) {
    char* str = (char*)malloc(strlen(text) + 1);
    if (str != NULL) {
        strcpy(str, text);
    }
    return str;  // Caller must free!
}

// Function owns the memory
void process_string(const char* text) {
    // Makes internal copy if needed
    // Caller doesn't need to worry about freeing
}
```

## Summary

**Key Points:**
- Every `malloc()` needs exactly one `free()`
- Free memory on ALL code paths (including error paths)
- Don't lose pointer references before freeing
- Use tools like Valgrind to detect leaks
- Document memory ownership clearly
- Test with longer running times to expose leaks

**Common Causes:**
1. Forgetting to call `free()`
2. Early returns without cleanup
3. Overwriting pointers
4. Failed reallocation handling
5. Incomplete data structure cleanup

**Best Practices:**
- Clean up in reverse order of allocation
- Use single cleanup points (goto cleanup pattern)
- Set pointers to NULL after freeing
- Test with memory leak detection tools
- Keep allocation and deallocation logic close together
