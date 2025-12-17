import java.util.stream.IntStream;

//Data Point Class that stores each points attributes efficiently
//This ensures the correct number of attributes, pertaining to the dimensionality found in file
public class Data_Point{
    private final Double[] attributes;
    private int truth_label;
    private final Double []norm_atts;
    private final int dimensionality;
    private double eucl_dist_from_center;
    private Data_Point home_cluster_center;


    //Ensures list does not contain extra doubles beyond dimensions
    public Data_Point(int dimensionality){
            this.dimensionality = dimensionality;
            attributes = new Double[dimensionality];
            truth_label = 0;
            norm_atts = new Double[dimensionality];
            //Need to fill arraylist before using .set in setAts()
            for(int i = 0; i < dimensionality; i++){
                attributes[i] = 0.0;
                norm_atts[i] = 0.0;
            }
            eucl_dist_from_center = Double.MAX_VALUE;
            home_cluster_center = null;
    }

    //Helper Functions
    //Setter for Attributes
    public void setAts(String[] sepAts){
        for(int j = 0; j < dimensionality; j++) {
            //Parse to final, correct variable, a double
            attributes[j] = Double.parseDouble(sepAts[j]);
        }
        truth_label = Integer.parseInt(sepAts[dimensionality]);
    }

    //Setter for closest center and its Euclidean distance from this
    public void set_L2_dist_N_cent(double least_eucl_dist, Data_Point closest_center){
        eucl_dist_from_center = least_eucl_dist;
        home_cluster_center = closest_center;
    }

    //Getter for Attributes (Used to find cluster centers)
    public Double[] getAts(){
        return attributes;
    }

    public double getTruth_label(){
        return truth_label;
    }

    //Getter for Euclidean Distance
    public double get_L2_dist_N(){return eucl_dist_from_center;}

    //Getter for Current Cluster Center
    public Data_Point get_home_cent(){return home_cluster_center;}

    //Prints attributes from point
    public void printAts(){
        //Iterates though all points attributes
        IntStream.range(0, dimensionality).mapToObj(i -> attributes[i] + " ").forEach(System.out::print);
    }

    /* Squared Euclidean Distance Calculator
    Purpose: To calculate the squared Euclidean distance between 2 data points
    Input: The Data_Point(usually a center) to compare this. to
    Output: returns the squared Euclidean distance
    */
    public double calc_sqr_eucl_dist(Data_Point p){
        double sqr_eucl_dist = 0;
        //Shouldn't happen, but checks dimensionality
        if (this.dimensionality != p.dimensionality)
            return 0;
        //Iterates through current dimensionality
        for (int i = 0; i < dimensionality; i++) {
            Double this_Att = attributes[i];
            Double p_Att = p.attributes[i];
          double d = this_Att - p_Att;
          //Adds up distance between each respective attribute
            // Between both points
          sqr_eucl_dist += d * d;
      }
        return sqr_eucl_dist;
    }

    /* Squared Euclidean Distance Calculator (For normalized Attributes)
    Purpose: To calculate the squared Euclidean distance between 2 data points
    Input: The Data_Point(usually a center) to compare this. to
    Output: returns the squared Euclidean distance
    */
    public double calc_sqr_eucl_dist_norm(Data_Point p){
        double sqr_eucl_dist = 0;
        //Shouldn't happen, but checks dimensionality
        if (this.dimensionality != p.dimensionality)
            return 0;
        //Iterates through current dimensionality
        for (int i = 0; i < dimensionality; i++) {
            //No reason to calculate identical columns
            if(!test.excluded.contains(i)) {
                Double this_nAtt = norm_atts[i];
                Double p_nAtt = p.norm_atts[i];
                Double d = this_nAtt - p_nAtt;
                //Adds up distance between each respective attribute
                // Between both points
                sqr_eucl_dist += d * d;
            }
        }
        return sqr_eucl_dist;
    }

    /* Normalization of Attributes Function
    Purpose: To calculate the normalized attributes based on min and max of said attribute
    Input: The min and max attribute values (column wise) of the entire data set
    Output: N/A (New attributes stored in class arraylist)
    */
    public void calc_norm_atts(Double[] min_Atts, Double[] max_Atts){
        for(int i = 0; i < dimensionality; i++){
            //As any identical column won't affect the data
            //Set said att to 0
            if (test.excluded.contains(i))
                norm_atts[i] = 0.0;
            else {
                double attribute = attributes[i];
                double norm_att = (attribute - min_Atts[i]) / (max_Atts[i] - min_Atts[i]);
                norm_atts[i] = norm_att;
            }
        }
    }

    //Setter and getter for normalized attributes
    public void setNormAts(String[] sepAts){
        for(int j = 0; j < dimensionality; j++) {
            //Parse to final, correct variable, a double
            norm_atts[j] = Double.parseDouble(sepAts[j]);
        }
    }
    public Double[] getNorm_atts(){return norm_atts;}
}


