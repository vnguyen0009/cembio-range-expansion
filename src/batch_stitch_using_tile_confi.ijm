input = getDirectory("Input directory");
output = getDirectory("Output directory");
list = getFileList(input);


for (i=0; i < list.length; i++) {
    sample = list[i];
    sample_id = replace(sample, "/", "");
    
    time_list = getFileList(input+sample);
    for (t=0; t < time_list.length; t++) {
    	time = time_list[t];
    	time_id = replace(time, "/", "");
    	out_fh = sample_id+"_"+time_id;
		action(input+sample+"/"+time, output, out_fh); // your function
    }
}

function action(input, output, fh) {
	run("Grid/Collection stitching", "type=[Positions from file] order=[Defined by TileConfiguration] directory=["+ input + "] layout_file=TileConfiguration.registered.txt fusion_method=[Linear Blending] regression_threshold=0.30 max/avg_displacement_threshold=2.50 absolute_displacement_threshold=3.50 computation_parameters=[Save memory (but be slower)] image_output=[Fuse and display]");
	saveAs("Tiff", output+fh);
    close();
}
