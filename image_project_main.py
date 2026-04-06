import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import webcolors
from sklearn.cluster import MeanShift, estimate_bandwidth
from tkinter import Tk, Toplevel, filedialog, Button, Label, Frame, ttk
from PIL import Image, ImageTk

# --- 1. CONFIGURATION -----------------------------------------
# --- 1. CONFIGURATION -----------------------------------------
COLOR_RANGES = {
    'red': {
        'lower': np.array([160, 100, 100]),
        'upper': np.array([180, 255, 255]),
        'label_color': (0, 0, 255) # BGR
    },
    'yellow': {
        # Widen the range to catch some yellow-greens
        'lower': np.array([0, 100, 100]),
        'upper': np.array([35, 255, 255]), # Changed from 30
        'label_color': (0, 255, 255) # BGR
    },
    'blue': {
        'lower': np.array([100, 100, 100]),
        'upper': np.array([120, 255, 255]),
        'label_color': (255, 0, 0) # BGR
    },
    'cyan': {
        'lower': np.array([80, 100, 100]),
        'upper': np.array([100, 255, 255]),
        'label_color': (255, 255, 0) # BGR
    },
    'magenta': {
        'lower': np.array([140, 100, 100]),
        'upper': np.array([160, 255, 255]),
        'label_color': (255, 0, 255) # BGR
    },
    'white': {
        'lower': np.array([0, 0, 200]),
        'upper': np.array([180, 30, 255]),
        'label_color': (255, 255, 255) # BGR
    },
    'green': {
        # Widen the range to catch yellow-greens
        'lower': np.array([35, 100, 100]), # Changed from 35
        'upper': np.array([85, 255, 255]),
        'label_color': (0, 255, 0) # BGR
    }
}
BASIC_COLORS = {
    'black': '#000000', 'white': '#FFFFFF', 'red': '#FF0000',
    # THIS IS THE KEY FIX: Use a more natural, darker green
    'green': '#008000', # Changed from #00FF00
    'blue': '#0000FF', 'yellow': '#FFFF00',
    'cyan': '#00FFFF', 'magenta': '#FF00FF'
}

# --- 2. CORE PROCESSING FUNCTIONS -----------------------------

def check_black_percentage(image):
    total_pixels = image.shape[0] * image.shape[1]
    if total_pixels == 0:
        return 100.0
    black_pixels = np.sum(np.all(image == [0, 0, 0], axis=-1))
    return (black_pixels / total_pixels) * 100

def highly_black(image):
    return check_black_percentage(image) > 99.999999

# *** THIS FUNCTION IS MODIFIED to handle hierarchy ***
def filter_and_draw_contours(contours, hierarchy, image, mode="all"):
    """
    Filters contours by area and draws them based on mode.
    - "all": Draws all filtered contours.
    - "outer": Draws only the outermost (parent) contours.
    """
    filtered_contours = []
    contours_image = image.copy()
    
    if hierarchy is None or len(hierarchy) == 0:
        for contour in contours:
             area = cv2.contourArea(contour)
             if area >= 19:
                filtered_contours.append(contour)
    else:
        # Use hierarchy to filter
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 19:
                continue
            
            if mode == "outer":
                # hierarchy[0][i][3] is the index of the parent contour
                # If it's -1, it has no parent, so it's an outer contour.
                parent = hierarchy[0][i][3]
                if parent != -1:
                    # This is an inner contour, so we skip it
                    continue
            
            filtered_contours.append(contour)
            
    cv2.drawContours(contours_image, filtered_contours, -1, (0, 255, 0), 2)
        
    return filtered_contours, contours_image

def run_watershed(binary_mask, color_image):
    sure_bg = cv2.dilate(binary_mask, np.ones((3, 3), np.uint8), iterations=3)
    dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    if len(color_image.shape) == 2:
        color_image_for_watershed = cv2.cvtColor(color_image, cv2.COLOR_GRAY2BGR)
    else:
        color_image_for_watershed = color_image.copy()

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    cv2.watershed(color_image_for_watershed, markers)
    watershed_edges = np.zeros_like(binary_mask)
    watershed_edges[markers == -1] = 255
    return watershed_edges

def plot_results(color_name, image_list):
    titles = [
        'Input Image', f'Only {color_name.title()} Regions', 'Black & White Mask',
        'Canny Edges', 'Watershed Edges', 'Combined (Canny + Watershed) Edges',
        'All Contours (Inner & Outer)', 'Filtered Contours (All)' # Plot shows all
    ]
    
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for i, (img, title) in enumerate(zip(image_list, titles)):
        axes[i].set_title(title)
        if len(img.shape) == 2:
            axes[i].imshow(img, cmap='gray')
        else:
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i].axis('off')

    plt.tight_layout()
    return fig

# *** THIS FUNCTION IS MODIFIED to return the outer contours image ***
def process_color_channel(image, color_name, lower_bound, upper_bound, label_color):
    print(f"--- Processing for color: {color_name.upper()} ---")
    
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    if color_name == 'red':
        lower_red1 = np.array([160, 50, 50])
        upper_red1 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
        
        lower_red2 = np.array([0, 50, 50])
        upper_red2 = np.array([10, 255, 255])
        mask2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
        
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        mask = cv2.inRange(hsv_image, lower_bound, upper_bound)
    
    result_image_color = cv2.bitwise_and(image, image, mask=mask)
    if highly_black(result_image_color):
        print(f"No significant '{color_name}' regions found.")
        return 0, None, None

    result_image_bw = np.zeros_like(result_image_color)
    result_image_bw[np.where(mask != 0)] = [255, 255, 255]

    gray_image = cv2.cvtColor(result_image_bw, cv2.COLOR_RGB2GRAY)
    canny_edges = cv2.Canny(gray_image, 100, 200)

    watershed_edges = run_watershed(gray_image, result_image_color) 
    
    combined_edges = cv2.bitwise_or(canny_edges, watershed_edges)

    # Use RETR_CCOMP to get hierarchy (parent/child)
    contours, hierarchy = cv2.findContours(combined_edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    
    contours_image_all = result_image_color.copy()
    cv2.drawContours(contours_image_all, contours, -1, (0, 255, 0), 2)

    # 1. Get "all" contours image (for the plot)
    filtered_contours_all, contours_image_filtered_all = filter_and_draw_contours(
        contours, hierarchy, result_image_color, mode="all"
    )
    num_filtered_contours = len(filtered_contours_all) # Count is based on "all"
    
    # 2. Get "outer" contours image (for the final blended image)
    _ , contours_image_outer_only = filter_and_draw_contours(
        contours, hierarchy, result_image_color, mode="outer"
    )

    # The plot will show all contours for reference
    plot_images = [
        image, result_image_color, result_image_bw,
        canny_edges, watershed_edges, combined_edges,
        contours_image_all, contours_image_filtered_all
    ]
    
    fig = plot_results(color_name, plot_images)
    
    # Return the "outer only" image for the main UI
    return num_filtered_contours, contours_image_outer_only, fig

# --- 3. DOMINANT COLOR ANALYSIS FUNCTIONS ---------------------
# (These functions are unchanged)

def closest_color(requested_color):
    min_colors = {}
    for name, hex_value in BASIC_COLORS.items():
        r_c, g_c, b_c = webcolors.hex_to_rgb(hex_value)
        rd = (r_c - requested_color[0]) ** 2
        gd = (g_c - requested_color[1]) ** 2
        bd = (b_c - requested_color[2]) ** 2
        min_colors[(rd + gd + bd)] = name
    return min_colors[min(min_colors.keys())]

def get_color_name(requested_color):
    try:
        return webcolors.rgb_to_name(requested_color)
    except ValueError:
        return closest_color(requested_color)

def get_dominant_colors(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image_rgb.reshape(-1, 3)
    bandwidth = estimate_bandwidth(pixels, quantile=0.2, n_samples=500)
    mean_shift = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    mean_shift.fit(pixels)
    main_colors = mean_shift.cluster_centers_.astype(int)
    color_names = [get_color_name(tuple(color)) for color in main_colors]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 6))
    ax1.imshow(image_rgb)
    ax1.set_title('Selected Image')
    ax1.axis('off')
    
    for i, (color, name) in enumerate(zip(main_colors, color_names)):
        ax2.plot([0, 1], [i, i], color=color / 255, linewidth=25)
        ax2.text(1.1, i, name, verticalalignment='center')
    ax2.set_title('Main Colors')
    ax2.axis('off')
    plt.tight_layout()
    
    return list(set(color_names)), fig

# --- 4. UI INTEGRATION ----------------------------------------

class ImageProcessorApp:
    def __init__(self, master):
        self.master = master
        master.title("Color-Based Object Detector")
        master.geometry("800x600")
        master.config(bg="#f0f0f0")

        self.image_path = None
        self.original_image = None
        self.tk_plot_widgets = [] 

        self.control_frame = Frame(master, bg="#e0e0e0", bd=2, relief="raised")
        self.control_frame.pack(side="top", fill="x", padx=10, pady=10)

        self.select_button = Button(self.control_frame, text="Select Image", command=self.select_image_ui, 
                                    font=("Arial", 12), bg="#4CAF50", fg="white", activebackground="#45a049")
        self.select_button.pack(side="left", padx=5, pady=5)

        self.process_button = Button(self.control_frame, text="Process Image", command=self.process_image_ui,
                                     font=("Arial", 12), bg="#008CBA", fg="white", activebackground="#007ba0", state="disabled")
        self.process_button.pack(side="left", padx=5, pady=5)

        self.status_label = Label(self.control_frame, text="Please select an image.", 
                                  font=("Arial", 10), bg="#e0e0e0", fg="#333333")
        self.status_label.pack(side="left", padx=10, pady=5)

        self.image_display_frame = Frame(master, bg="white", bd=2, relief="sunken")
        self.image_display_frame.pack(side="top", expand=True, fill="both", padx=10, pady=10)

        self.image_label = Label(self.image_display_frame, bg="white")
        self.image_label.pack(expand=True, fill="both")

    def select_image_ui(self):
        file_path = filedialog.askopenfilename(
            title="Select an image file",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp")]
        )
        if file_path:
            self.image_path = file_path
            self.status_label.config(text=f"Selected: {self.image_path.split('/')[-1]}")
            
            self.original_image = cv2.imread(self.image_path)
            if self.original_image is None:
                self.status_label.config(text="Error: Could not read image.", fg="red")
                self.process_button.config(state="disabled")
                return

            display_img = self.resize_image_for_display(self.original_image.copy(), max_dim=500)
            img_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            self.tk_img = ImageTk.PhotoImage(img_pil)
            self.image_label.config(image=self.tk_img)
            self.image_label.image = self.tk_img

            self.process_button.config(state="normal")
            self.status_label.config(fg="#333333")
        else:
            self.status_label.config(text="No image selected.")
            self.process_button.config(state="disabled")

    def resize_image_for_display(self, image, max_dim=500):
        h, w = image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image

    def process_image_ui(self):
        if self.original_image is None:
            self.status_label.config(text="Please select an image first.", fg="red")
            return
        
        self.status_label.config(text="Processing image... This may take a moment.", fg="#008CBA")
        self.master.update_idletasks()

        self.tk_plot_widgets = []
        plt.close('all')

        h, w = self.original_image.shape[:2]
        new_size = (600, 400) if h < w else (400, 600)
        processed_image = cv2.resize(self.original_image, new_size)

        dominant_color_names, dominant_colors_fig = get_dominant_colors(processed_image)
        self.status_label.config(text=f"Dominant colors found: {', '.join(dominant_color_names)}", fg="#333333")

        results_window = Toplevel(self.master)
        results_window.title("Processing Results")
        results_window.geometry("1000x800")
        results_window.config(bg="#f8f8f8")
        
        notebook = ttk.Notebook(results_window)
        notebook.pack(pady=10, padx=10, fill="both", expand=True)

        dominant_frame = ttk.Frame(notebook)
        notebook.add(dominant_frame, text='Dominant Colors')
        
        canvas_dc = FigureCanvasTkAgg(dominant_colors_fig, master=dominant_frame)
        canvas_dc.draw()
        canvas_dc.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.tk_plot_widgets.append(canvas_dc)

        all_contour_images = [] 

        for name in dominant_color_names:
            if name in COLOR_RANGES:
                params = COLOR_RANGES[name]
                
                # *** THIS IS THE KEY CHANGE ***
                # 'contour_img' is now the "outer_only" image
                # 'fig' is the 8-panel plot
                count, contour_img, fig = process_color_channel(
                    processed_image, name, 
                    params['lower'], params['upper'], params['label_color']
                )
                
                print(f"Found {count} '{name}' objects.")
                
                if fig is not None:
                    color_frame = ttk.Frame(notebook)
                    notebook.add(color_frame, text=f'{name.title()} Analysis ({count})')
                    
                    canvas = FigureCanvasTkAgg(fig, master=color_frame)
                    canvas.draw()
                    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
                    self.tk_plot_widgets.append(canvas)
                
                if contour_img is not None:
                    # We add the "outer_only" image to our list
                    all_contour_images.append(contour_img) 
                    cv2.imwrite(f'{name}_final_contours_outer.png', contour_img)
            else:
                print(f"Skipping '{name}': No processing parameters defined.")

        if all_contour_images:
            # Create the blended image from the "outer_only" images
            blended_image = np.zeros_like(processed_image)
            for img in all_contour_images:
                blended_image = cv2.add(blended_image, img)
            
            blended_filename = 'Blended_Image_Outer_Shapes.png'
            cv2.imwrite(blended_filename, blended_image)
            print(f"Blended Image saved as '{blended_filename}'")

            final_frame = ttk.Frame(notebook)
            notebook.add(final_frame, text='Final Blended Image (Outer Shapes)')

            try:
                img_pil = Image.open(blended_filename)
                img_pil.thumbnail((900, 700), Image.Resampling.LANCZOS)
                tk_blended_img = ImageTk.PhotoImage(img_pil)
                
                blended_label = Label(final_frame, image=tk_blended_img)
                blended_label.image = tk_blended_img
                blended_label.pack(pady=20, padx=20)
                
                self.tk_plot_widgets.append(tk_blended_img)

            except Exception as e:
                print(f"Error loading blended image for UI: {e}")
                Label(final_frame, text=f"Error displaying blended image: {e}").pack()

        else:
            print("No objects were detected for any color to blend.")

        self.status_label.config(text="Processing complete. Check the results window.", fg="#3Nothing")
        plt.close('all')


if __name__ == "__main__":
    root = Tk()
    app = ImageProcessorApp(root)
    root.mainloop()